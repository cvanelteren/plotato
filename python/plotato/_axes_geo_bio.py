"""Cartographic, WCS astronomy, dynamical systems, scientific projection, chemistry, and biosciences methods for Plotato Axes."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ._axes_helpers import Mappable, _coerce_single_color, _format_xarray_label
from ._typing import BasemapName, ScalebarUnits, StabilityKind
from .colors import Colormap, parse_color_rgba, rgba_to_hex
from .wcs import WcsCoordsProxy, WcsOverlayProxy, WcsTransform, _to_deg

if TYPE_CHECKING:
    from .axes import Axes


class _AxesGeoBioMixin:
    """Cartographic, WCS astronomy, dynamical systems, scientific projection, chemistry, and biosciences methods for Plotato Axes."""

    def _is_geo_projection(self) -> bool:
        try:
            spec_doc = json.loads(self._handle.spec_meta_json())
            ax_d = self._find_ax_spec_in_doc(spec_doc, self._id)
            proj = ax_d.get("projection") if isinstance(ax_d, dict) else None
            return isinstance(proj, dict) and "Geo" in proj
        except Exception:
            pass
        p = self.projection
        return p not in (
            "2d",
            "twod",
            "3d",
            "threed",
            "polar",
            "cartesian",
            "rectilinear",
            "ternary",
            "taylor",
        )

    def _geo_projection_info(
        self,
    ) -> tuple[str, tuple[float, float] | None, tuple[float, float] | None]:
        """Return `(geo_projection_kind, lonlim, latlim)` from this axes' Rust spec."""
        try:
            spec_doc = json.loads(self._handle.spec_meta_json())
            ax_d = self._find_ax_spec_in_doc(spec_doc, self._id)
            proj = ax_d.get("projection") if isinstance(ax_d, dict) else None
            if isinstance(proj, dict) and "Geo" in proj:
                g = proj["Geo"]
                pk = g.get("projection", "Equirectangular")
                if isinstance(pk, dict) and pk:
                    kind = next(iter(pk.keys())).lower()
                else:
                    kind = str(pk).lower()
                ll = g.get("lonlim")
                la = g.get("latlim")
                lonlim = (
                    (float(ll[0]), float(ll[1]))
                    if (isinstance(ll, (list, tuple)) and len(ll) == 2)
                    else None
                )
                latlim = (
                    (float(la[0]), float(la[1]))
                    if (isinstance(la, (list, tuple)) and len(la) == 2)
                    else None
                )
                return (kind, lonlim, latlim)
        except Exception:
            pass
        return ("", None, None)

    def coastlines(
        self,
        resolution: str = "110m",
        *,
        cache_dir: Any = None,
        color: Any = None,
        linewidth: float = 0.55,
        download: bool = False,
        **kwargs: Any,
    ) -> Axes:
        """Draw geographic coastlines using bundled 110m or cached 50m/10m Natural Earth data.

        Parameters
        ----------
        resolution : {'110m', '50m', '10m'}, default '110m'
            Natural Earth coastline scale; ``'110m'`` uses the bundled offline
            coastline vectors while ``'50m'`` and ``'10m'`` read from cache.
        cache_dir : str, PathLike, or None, optional
            Filesystem directory path storing cached Natural Earth coastline
            datasets when requesting ``'50m'`` or ``'10m'`` resolution.
        color : str, tuple, or None, optional
            Stroke color specification (CSS/hex name or RGB/RGBA tuple) for
            cached high-resolution coastlines; defaults to ``'#334155'``.
        linewidth : float, default 0.55
            Coastline stroke width in points.
        download : bool, default False
            When ``True``, allow fetching missing 50m or 10m Natural Earth
            coastlines into ``cache_dir``.
        **kwargs : Any
            Additional keyword arguments reserved for forward compatibility.

        Returns
        -------
        Axes
            This geographic axes handle for method chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.4)
        >>> ax.coastlines(resolution="110m", linewidth=0.6)
        >>> ax.format(borders=True, grid=True, title="Global Coastlines")
        >>> svg = fig.to_svg()
        >>> assert "<svg" in svg
        """
        res_norm = str(resolution).strip().lower()
        if res_norm in ("50m", "50", "medium", "10m", "10", "high", "fine"):
            from . import geo_io as _geo_io

            info = _geo_io.load_natural_earth(
                "coastlines",
                resolution=resolution,
                cache_dir=cache_dir,
                download=bool(download),
            )
            if info.get("from_cache") and info.get("lines"):
                col = _coerce_single_color(color) or "#334155"
                for line in info["lines"]:
                    if len(line) >= 2:
                        xs = [float(p[0]) for p in line]
                        ys = [float(p[1]) for p in line]
                        self.plot(xs, ys, color=col, linewidth=float(linewidth))
                return self
        self.format(coast=True)
        return self

    def transform_vectors(
        self,
        lon: Any,
        lat: Any,
        u: Any,
        v: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rotate zonal/meridional ``(u, v)`` vectors into this Geo axes' projected tangent frame.

        Preserves true vector magnitude and exact local geodesic tangent direction across all
        51 native projections, including near the poles and antimeridian.

        Parameters
        ----------
        lon, lat : array-like
            Geographic longitudes and latitudes in degrees.
        u, v : array-like
            Zonal (eastward) and meridional (northward) vector components.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Transformed ``(u_proj, v_proj)`` arrays matching the broadcasted input shape.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> lon = np.linspace(-120.0, 120.0, 9)
        >>> lat = np.linspace(-45.0, 45.0, 9)
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.2)
        >>> u_proj, v_proj = ax.transform_vectors(lon, lat, np.full_like(lon, 10.0), np.full_like(lat, 2.5))
        >>> assert u_proj.shape == lon.shape and v_proj.shape == lat.shape
        """
        lon_a, lat_a, u_a, v_a = np.broadcast_arrays(
            np.asarray(lon, dtype=np.float64),
            np.asarray(lat, dtype=np.float64),
            np.asarray(u, dtype=np.float64),
            np.asarray(v, dtype=np.float64),
        )
        shape = u_a.shape
        ut, vt = self._handle.transform_vectors_axes(
            self._id,
            lon_a.ravel(),
            lat_a.ravel(),
            u_a.ravel(),
            v_a.ravel(),
        )
        return (
            np.asarray(ut, dtype=np.float64).reshape(shape),
            np.asarray(vt, dtype=np.float64).reshape(shape),
        )

    def geo_streamplot(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Mappable | Axes:
        """Draw pole-safe spherical RK4 streamlines on a geographic map projection.

        If this axes is not yet geographic, switches it to Plate Carree automatically.
        Supports all ``ax.streamplot`` options including ``density``, ``cmap``,
        ``linewidth=(min_lw, max_lw)``, ``vary_linewidth=True``, and ``arrowsize``.

        Parameters
        ----------
        *args : array-like
            Positional coordinate and velocity field arguments ``(lon, lat, u, v)``
            forwarded to ``ax.streamplot(...)``.
        **kwargs : Any
            Streamline styling keyword arguments such as ``density``, ``color``,
            ``cmap``, ``linewidth``, ``vary_linewidth``, and ``arrowsize``.

        Returns
        -------
        Mappable or Axes
            Color-mapped streamline handle when ``color`` is a scalar field, or
            this geographic ``Axes`` instance otherwise.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> lon = np.linspace(-180.0, 180.0, 24)
        >>> lat = np.linspace(-75.0, 75.0, 16)
        >>> LON, LAT = np.meshgrid(lon, lat)
        >>> u = 12.0 * np.cos(np.deg2rad(LAT))
        >>> v = 4.0 * np.sin(np.deg2rad(2.0 * LON))
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.4)
        >>> ax.geo_streamplot(lon, lat, u, v, density=0.8, color="#2563eb")
        >>> ax.format(coast=True, title="Zonal Wind Streamlines")
        >>> assert "<svg" in fig.to_svg()
        """
        if not self._is_geo_projection():
            self._handle.set_axes_projection_geo(self._id, "plate_carree")
        return self.streamplot(*args, **kwargs)

    def _geo_cf_2d_plot(
        self,
        method_name: str,
        args: tuple[Any, ...],
        *,
        dataset: Any = None,
        cyclic_wrap: bool | None = None,
        coast: bool | None = None,
        title: str | None = None,
        autoformat: bool = True,
        colorbar: Any = None,
        colorbar_kw: Mapping[str, Any] | None = None,
        kwargs: dict[str, Any],
    ) -> Mappable:
        """Shared CF-Conventions auto-mapping path for `geo_contourf`, `geo_pcolormesh`, and `geo_contour`."""
        from ._axes_helpers import _is_duck_xarray_dataarray
        from .xarray_cf import _prepare_geo_field, extract_cf_metadata

        call_kw = dict(kwargs)
        eff_cb_kw: dict[str, Any] = dict(colorbar_kw) if colorbar_kw is not None else {}

        if len(args) >= 1 and _is_duck_xarray_dataarray(args[0]):
            da = args[0]
            meta = extract_cf_metadata(da, dataset=dataset)

            if not self._is_geo_projection():
                proj_name = meta.projection_hint or (
                    "robin" if meta.is_cyclic_lon else "plate_carree"
                )
                proj_call_kw: dict[str, Any] = {}
                if "lon_0" in meta.projection_kw:
                    proj_call_kw["center_lon"] = float(meta.projection_kw["lon_0"])
                if "lat_0" in meta.projection_kw:
                    proj_call_kw["center_lat"] = float(meta.projection_kw["lat_0"])
                if "standard_parallels" in meta.projection_kw:
                    sp = meta.projection_kw["standard_parallels"]
                    proj_call_kw["std_parallels"] = (float(sp[0]), float(sp[1]))
                if "std_parallel" in meta.projection_kw:
                    proj_call_kw["std_parallel"] = float(
                        meta.projection_kw["std_parallel"]
                    )
                if "pole_lon" in meta.projection_kw:
                    proj_call_kw["pole_lon"] = float(meta.projection_kw["pole_lon"])
                if "pole_lat" in meta.projection_kw:
                    proj_call_kw["pole_lat"] = float(meta.projection_kw["pole_lat"])
                self._handle.set_axes_projection_geo(
                    self._id, proj_name, **proj_call_kw
                )

            lon, lat, z_arr = _prepare_geo_field(da, meta, cyclic_wrap=cyclic_wrap)
            eff_args: tuple[Any, ...] = (lon, lat, z_arr) + tuple(args[1:])

            if autoformat:
                if meta.is_diverging:
                    has_explicit_color = (
                        call_kw.get("cmap") is not None
                        or call_kw.get("colormap") is not None
                        or call_kw.get("colors") is not None
                        or (
                            method_name == "contour"
                            and call_kw.get("color") is not None
                        )
                    )
                    if not has_explicit_color:
                        call_kw["cmap"] = meta.recommended_cmap
                    explicit_levels = call_kw.get("levels")
                    is_seq_levels = explicit_levels is not None and not isinstance(
                        explicit_levels, (int, float, np.number, bool)
                    )
                    if (
                        call_kw.get("norm") is None
                        and call_kw.get("vmin") is None
                        and call_kw.get("vmax") is None
                        and not is_seq_levels
                    ):
                        call_kw["vmin"] = meta.recommended_vmin
                        call_kw["vmax"] = meta.recommended_vmax
                if meta.colorbar_label and "label" not in eff_cb_kw:
                    eff_cb_kw["label"] = meta.colorbar_label

            want_coast = (
                bool(coast)
                if coast is not None
                else (
                    method_name in ("contourf", "pcolormesh")
                    or self._last_mappable is None
                )
            )
            if want_coast:
                self.format(coast=True)

            mappable = getattr(self, method_name)(
                *eff_args,
                autoformat=False,
                colorbar=colorbar,
                colorbar_kw=eff_cb_kw or None,
                **call_kw,
            )
            if autoformat and meta.colorbar_label:
                mappable.cbar_label = meta.colorbar_label

            eff_title = (
                title if title is not None else (meta.title if autoformat else None)
            )
            if eff_title:
                has_existing_title = False
                try:
                    spec_doc = json.loads(self._handle.spec_meta_json())
                    ax_d = self._find_ax_spec_in_doc(spec_doc, self._id)
                    if isinstance(ax_d, dict):
                        has_existing_title = bool(
                            (ax_d.get("config") or {}).get("title")
                        )
                except Exception:
                    pass
                if title is not None or not has_existing_title:
                    self.format(title=eff_title)
            return mappable

        # Non-DataArray path: ensure geographic axes and optional cyclic wrap.
        if not self._is_geo_projection():
            self._handle.set_axes_projection_geo(self._id, "plate_carree")

        eff_raw_args = list(args)
        if cyclic_wrap is True and len(eff_raw_args) >= 3:
            from . import geo_io as _geo_io

            z_cyc, lon_cyc = _geo_io.add_cyclic(eff_raw_args[2], eff_raw_args[0])
            eff_raw_args[0] = lon_cyc
            eff_raw_args[2] = z_cyc

        if coast is True:
            self.format(coast=True)

        mappable = getattr(self, method_name)(
            *eff_raw_args,
            autoformat=autoformat,
            colorbar=colorbar,
            colorbar_kw=eff_cb_kw or None,
            **call_kw,
        )
        if title is not None:
            self.format(title=title)
        return mappable

    def geo_contourf(
        self,
        *args: Any,
        dataset: Any = None,
        cyclic_wrap: bool | None = None,
        coast: bool | None = None,
        title: str | None = None,
        autoformat: bool = True,
        colorbar: Any = None,
        colorbar_kw: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Mappable:
        """Draw filled geographic contours with automatic xarray CF-Conventions mapping.

        Accepts either an `xarray.DataArray` (auto-detecting lon/lat, `[0, 360]`
        cyclic wrapping, coastlines, colorbar label with units, title, and
        diverging colormap/norm) or raw `(lon, lat, Z)` arrays. Switches a
        non-geographic axes to a map projection automatically.

        Parameters
        ----------
        *args : xarray.DataArray or (lon, lat, Z)
            CF-compliant 2D `DataArray` or raw longitude, latitude, and scalar grid arrays.
        dataset : xarray.Dataset or Mapping, optional
            Optional parent Dataset for resolving external CF `grid_mapping` variables.
        cyclic_wrap : bool, optional
            Override automatic cyclic longitude seam wrapping.
        coast : bool, optional
            Draw Natural Earth coastlines (defaults to `True` for CF DataArrays).
        title : str, optional
            Explicit axes title overriding CF `long_name` / `standard_name`.
        autoformat : bool, default True
            Apply CF-inferred labels, title, and diverging colormap/bounds.
        colorbar : bool or str, optional
            Attach a colorbar (e.g. `"b"`, `"r"`, or `True`).
        colorbar_kw : Mapping, optional
            Extra keyword arguments passed to `colorbar(...)`.

        Returns
        -------
        Mappable
            Discrete contour handle with `cbar_label` populated from CF metadata.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> lon = np.linspace(-180.0, 180.0, 36)
        >>> lat = np.linspace(-80.0, 80.0, 18)
        >>> LON, LAT = np.meshgrid(lon, lat)
        >>> anomaly = np.cos(np.deg2rad(2.0 * LAT)) * np.sin(np.deg2rad(LON))
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.4)
        >>> m = ax.geo_contourf(lon, lat, anomaly, levels=9, cmap="IceFire", coast=True)
        >>> ax.colorbar(m, loc="b", label=r"Anomaly ($\\Delta T$)")
        >>> assert "<svg" in fig.to_svg()
        """
        return self._geo_cf_2d_plot(
            "contourf",
            args,
            dataset=dataset,
            cyclic_wrap=cyclic_wrap,
            coast=coast,
            title=title,
            autoformat=autoformat,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            kwargs=kwargs,
        )

    def geo_pcolormesh(
        self,
        *args: Any,
        dataset: Any = None,
        cyclic_wrap: bool | None = None,
        coast: bool | None = None,
        title: str | None = None,
        autoformat: bool = True,
        colorbar: Any = None,
        colorbar_kw: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Mappable:
        """Draw a geographic pseudocolor mesh with automatic xarray CF-Conventions mapping.

        Accepts either an `xarray.DataArray` (rectilinear or 2D curvilinear lon/lat,
        auto-detecting `[0, 360]` cyclic wrapping, coastlines, colorbar label with
        units, title, and diverging colormap/norm) or raw `(lon, lat, Z)` arrays.

        Parameters
        ----------
        *args : xarray.DataArray or (lon, lat, Z)
            CF-compliant 2D `DataArray` or raw longitude, latitude, and scalar grid arrays.
        dataset : xarray.Dataset or Mapping, optional
            Optional parent Dataset for resolving external CF `grid_mapping` variables.
        cyclic_wrap : bool, optional
            Override automatic cyclic longitude seam wrapping.
        coast : bool, optional
            Draw Natural Earth coastlines (defaults to `True` for CF DataArrays).
        title : str, optional
            Explicit axes title overriding CF `long_name` / `standard_name`.
        autoformat : bool, default True
            Apply CF-inferred labels, title, and diverging colormap/bounds.
        colorbar : bool or str, optional
            Attach a colorbar (e.g. `"b"`, `"r"`, or `True`).
        colorbar_kw : Mapping, optional
            Extra keyword arguments passed to `colorbar(...)`.

        Returns
        -------
        Mappable
            Color-mapped handle with `cbar_label` populated from CF metadata.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> lon = np.linspace(-180.0, 180.0, 36)
        >>> lat = np.linspace(-80.0, 80.0, 18)
        >>> LON, LAT = np.meshgrid(lon, lat)
        >>> field = np.sin(np.deg2rad(LAT)) * np.cos(np.deg2rad(LON))
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.4)
        >>> m = ax.geo_pcolormesh(lon, lat, field, cmap="Viridis", coast=True)
        >>> ax.colorbar(m, loc="b", label="Field ($Z$)")
        >>> assert "<svg" in fig.to_svg()
        """
        return self._geo_cf_2d_plot(
            "pcolormesh",
            args,
            dataset=dataset,
            cyclic_wrap=cyclic_wrap,
            coast=coast,
            title=title,
            autoformat=autoformat,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            kwargs=kwargs,
        )

    def geo_contour(
        self,
        *args: Any,
        dataset: Any = None,
        cyclic_wrap: bool | None = None,
        coast: bool | None = None,
        title: str | None = None,
        autoformat: bool = True,
        colorbar: Any = None,
        colorbar_kw: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Mappable:
        """Draw geographic isoline contours with automatic xarray CF-Conventions mapping.

        Accepts either an `xarray.DataArray` (auto-detecting lon/lat, `[0, 360]`
        cyclic wrapping, colorbar label with units, coastlines on empty axes, and
        diverging colormap/norm) or raw `(lon, lat, Z)` arrays.

        Parameters
        ----------
        *args : xarray.DataArray or (lon, lat, Z)
            CF-compliant 2D `DataArray` or raw longitude, latitude, and scalar grid arrays.
        dataset : xarray.Dataset or Mapping, optional
            Optional parent Dataset for resolving external CF `grid_mapping` variables.
        cyclic_wrap : bool, optional
            Override automatic cyclic longitude seam wrapping.
        coast : bool, optional
            Draw Natural Earth coastlines (defaults to `True` on a fresh axes).
        title : str, optional
            Explicit axes title overriding CF `long_name` / `standard_name`.
        autoformat : bool, default True
            Apply CF-inferred labels, title, and diverging colormap/bounds.
        colorbar : bool or str, optional
            Attach a colorbar (e.g. `"b"`, `"r"`, or `True`).
        colorbar_kw : Mapping, optional
            Extra keyword arguments passed to `colorbar(...)`.

        Returns
        -------
        Mappable
            Contour handle with `cbar_label` populated from CF metadata.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> lon = np.linspace(-180.0, 180.0, 36)
        >>> lat = np.linspace(-80.0, 80.0, 18)
        >>> LON, LAT = np.meshgrid(lon, lat)
        >>> pressure = 1013.0 + 18.0 * np.cos(np.deg2rad(2.0 * LAT)) * np.cos(np.deg2rad(LON))
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.4)
        >>> _ = ax.geo_contour(lon, lat, pressure, levels=7, color="#1e293b", coast=True)
        >>> ax.format(title="Sea-Level Pressure ($p$)")
        >>> assert "<svg" in fig.to_svg()
        """
        return self._geo_cf_2d_plot(
            "contour",
            args,
            dataset=dataset,
            cyclic_wrap=cyclic_wrap,
            coast=coast,
            title=title,
            autoformat=autoformat,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            kwargs=kwargs,
        )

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
        edgecolor: Any = None,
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
    ) -> dict[str, Any]:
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

        common_kw: dict[str, Any] = {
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
        values: Any = None,
        *,
        kind: str = "dorling",
        color_values: Any = None,
        labels: Any = None,
        country: bool = False,
        resolution: str = "110m",
        cache_dir: Any = None,
        cmap: Any = "Viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        edgecolor: Any = None,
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
        colorbar_kw: Mapping[str, Any] | None = None,
        label: str | None = None,
        zorder: int | None = None,
    ) -> dict[str, Any]:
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

        common_kw: dict[str, Any] = {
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
            lbls_arr = [str(s) for s in labels] if labels is not None else None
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
            cb_kw: dict[str, Any] = dict(colorbar_kw) if colorbar_kw is not None else {}
            if label is not None and "label" not in cb_kw:
                cb_kw["label"] = label
            if isinstance(colorbar, str) and "loc" not in cb_kw:
                cb_kw["loc"] = colorbar
            self.colorbar(mappable, **cb_kw)
        return res

    def geo_inset_zoom(
        self,
        extent: Sequence[float],
        bounds: Sequence[float] = (0.04, 0.04, 0.30, 0.28),
        *,
        proj: str | None = None,
        edgecolor: Any = "#d62728",
        facecolor: Any = None,
        fill_alpha: float = 0.14,
        linewidth: float = 1.2,
        dashed: bool = False,
        connectors: bool = True,
        title: str | None = None,
        copy_parent_layers: bool = True,
        coast: bool | None = None,
        borders: bool | None = None,
        grid: bool | None = None,
        labels: bool = False,
    ) -> Axes:
        """Create a regional geographic inset zoom callout with highlighted ROI box and leader lines.

        Draws a projected ROI bounding polygon on the parent map, creates a zoomed regional
        Geo inset map at `bounds` (in parent axes-fraction coordinates `[x, y, w, h]`), and
        connects the ROI to the inset with geodesic/crisp leader lines.

        Parameters
        ----------
        extent : sequence of 4 floats
            Regional zoom extent ``(lon_min, lon_max, lat_min, lat_max)`` in degrees.
        bounds : sequence of 4 floats, default (0.04, 0.04, 0.30, 0.28)
            Inset placement ``[x, y, width, height]`` in axes-fraction coordinates.
        proj : str, optional
            Optional map projection for the inset (defaults to PlateCarree).
        edgecolor : str, tuple, or None, default "#d62728"
            Border color specification (hex/CSS color or RGB/RGBA tuple) for the
            ROI box, inset frame, and leader lines.
        facecolor : str, tuple, or None, optional
            Optional translucent fill color specification (hex/CSS name or RGBA
            tuple) shading the ROI polygon on the parent map.
        fill_alpha : float, default 0.14
            Fill opacity in ``[0.0, 1.0]`` for the shaded ROI box on the parent map.
        linewidth : float, default 1.2
            Stroke width in points for the ROI box, inset border, and leader lines.
        dashed : bool, default False
            When ``True``, draw dashed ROI border and connector lines.
        connectors : bool, default True
            When ``True``, draw leader lines linking the ROI corners to the inset box.
        title : str or None, optional
            Optional short title displayed above the regional inset axes.
        copy_parent_layers : bool, default True
            Clone parent choropleth polygons and data series into the regional inset.
        coast : bool or None, optional
            Override coastline visibility inside the regional inset map.
        borders : bool or None, optional
            Override country border visibility inside the regional inset map.
        grid : bool or None, optional
            Override lat/lon graticule visibility inside the regional inset map.
        labels : bool, default False
            When ``True``, draw lat/lon degree labels around the inset frame.

        Returns
        -------
        Axes
            The newly created regional inset Axes handle for further customization.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.8)
        >>> ax.basemap("minimal")
        >>> inset = ax.geo_inset_zoom((-12.0, 32.0, 35.0, 62.0), bounds=(0.04, 0.05, 0.30, 0.28), title="Europe")
        >>> assert inset is not None and "<svg" in fig.to_svg()
        """
        ext_vals = [float(v) for v in extent]
        if len(ext_vals) != 4:
            raise ValueError(
                f"geo_inset_zoom extent must be (lon_min, lon_max, lat_min, lat_max), got {extent!r}"
            )
        bnd_vals = [float(v) for v in bounds]
        if len(bnd_vals) != 4:
            raise ValueError(
                f"geo_inset_zoom bounds must be (x, y, width, height), got {bounds!r}"
            )
        inset_id = self._handle.add_geo_inset_zoom(
            self._id,
            ext_vals,
            bnd_vals,
            inset_projection=str(proj) if proj is not None else None,
            edgecolor=_coerce_single_color(edgecolor),
            facecolor=_coerce_single_color(facecolor),
            fill_alpha=float(fill_alpha),
            linewidth=float(linewidth),
            dashed=bool(dashed),
            show_connectors=bool(connectors),
            title=str(title) if title is not None else None,
            copy_parent_layers=bool(copy_parent_layers),
            show_coastlines=bool(coast) if coast is not None else None,
            show_borders=bool(borders) if borders is not None else None,
            show_graticules=bool(grid) if grid is not None else None,
            show_labels=bool(labels),
        )
        from .axes import Axes as _Axes

        inset_ax = _Axes(self._figure, self._handle, inset_id)
        inset_ax._is_inset = True
        self._insets.append(inset_ax)
        return inset_ax

    def fixed_points(
        self,
        x: Any,
        y: Any,
        stability: StabilityKind | Sequence[StabilityKind] | Any,
        *,
        labels: Sequence[str | None] | None = None,
        color: Any = None,
        bifurcation_color: Any = None,
        s: float = 48.0,
        size: float | None = None,
        edgewidth: float = 1.6,
        fontsize: float = 8.5,
        show_legend: bool | None = None,
        stable_label: str = "Stable",
        unstable_label: str = "Unstable",
        saddle_label: str = "Saddle / half-stable",
        bifurcation_label: str = "Bifurcation",
        zorder: int | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Plot Strogatz-style equilibrium and bifurcation markers on a phase portrait.

        Parameters
        ----------
        x : array-like of float
            Horizontal phase-space or parameter coordinates of the equilibrium
            or bifurcation points (1D NumPy array or Python sequence of floats).
        y : array-like of float
            Vertical phase-space state coordinates matching ``x`` in length
            (1D NumPy array or Python sequence of floats).
        stability : sequence of {"stable", "unstable", "saddle", "bifurcation"}
            Stability classification drawn as filled circle, open circle, half-filled
            circle, or diamond respectively.
        labels : sequence of str or None, optional
            Optional inline point labels positioned beside each marker.
        color : str, tuple, or None, optional
            Primary marker stroke and fill color specification (hex/CSS color or
            RGB/RGBA tuple) for stable, unstable, and saddle equilibria.
        bifurcation_color : str, tuple, or None, optional
            Accent color specification (hex/CSS color or RGB/RGBA tuple) used
            for diamond bifurcation markers.
        s : float, default 48.0
            Marker area in ``pt**2``.
        size : float or None, optional
            Alias for ``s`` overriding marker area in ``pt**2`` when provided.
        edgewidth : float, default 1.6
            Marker outline stroke width in points.
        fontsize : float, default 8.5
            Font size in points for inline point labels.
        show_legend : bool or None, optional
            Explicitly include stability entries in the legend; defaults to
            matching ``legend``.
        stable_label : str, default "Stable"
            Legend label for stable equilibrium markers.
        unstable_label : str, default "Unstable"
            Legend label for unstable equilibrium markers.
        saddle_label : str, default "Saddle / half-stable"
            Legend label for saddle or half-stable equilibrium markers.
        bifurcation_label : str, default "Bifurcation"
            Legend label for bifurcation point diamond markers.
        zorder : int or None, optional
            Drawing order layer for the equilibrium markers.
        legend : bool, str, or None, optional
            Legend placement specifier (for example ``True``, ``"ur"``, or
            ``"b"``) forwarded to ``ax.legend(...)`` when truthy.
        legend_kw : dict or None, optional
            Extra keyword arguments passed to ``ax.legend(...)``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-1.6, 1.6, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, x - x ** 3, color="#64748b", lw=1.4)
        >>> ax.fixed_points([-1.0, 0.0, 1.0], [0.0, 0.0, 0.0], ["stable", "unstable", "stable"], legend="ur")
        >>> ax.format(xlabel="State ($x$)", ylabel=r"Velocity ($\\dot{x}$)")
        >>> assert "<svg" in fig.to_svg()
        """
        eff_size = float(size) if size is not None else float(s)
        want_legend = legend is not None and legend is not False
        eff_show_legend = (
            bool(show_legend) if show_legend is not None else bool(want_legend)
        )
        lbl_list = (
            [None if item is None else str(item) for item in labels]
            if labels is not None
            else None
        )
        self._handle.add_fixed_points(
            self._id,
            x,
            y,
            stability,
            labels=lbl_list,
            color=_coerce_single_color(color),
            bifurcation_color=_coerce_single_color(bifurcation_color),
            marker_size=eff_size,
            edge_width=float(edgewidth),
            label_fontsize=float(fontsize),
            show_legend=eff_show_legend,
            stable_label=str(stable_label),
            unstable_label=str(unstable_label),
            saddle_label=str(saddle_label),
            bifurcation_label=str(bifurcation_label),
            zorder=int(zorder) if zorder is not None else None,
        )
        if want_legend:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return self

    equilibria = fixed_points

    def bifurcation(
        self,
        x: Any,
        y: Any,
        stable: Any,
        *,
        color: Any = None,
        unstable_color: Any = None,
        lw: float = 2.0,
        linewidth: float | None = None,
        unstable_ls: str = "--",
        unstable_linestyle: str | None = None,
        mark_bifurcations: bool = True,
        bifurcation_color: Any = None,
        bifurcation_size: float = 48.0,
        label: str | None = None,
        stable_label: str | None = "Stable",
        unstable_label: str | None = "Unstable",
        alpha: float = 1.0,
        zorder: int | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Plot a bifurcation diagram branch split into solid (stable) and dashed (unstable) curves.

        Parameters
        ----------
        x : array-like of float
            1D sequence or NumPy array of control or bifurcation parameter
            values ordered along the branch.
        y : array-like of float
            1D sequence or NumPy array of equilibrium state values ``x*(r)``
            corresponding to each entry in ``x``.
        stable : array-like of bool
            1D boolean mask matching ``x`` indicating stable (solid curve)
            versus unstable (dashed curve) branch segments.
        color : str, tuple, or None, optional
            Stroke color specification (hex/CSS color or RGB/RGBA tuple) for
            stable branch segments.
        unstable_color : str, tuple, or None, optional
            Optional distinct stroke color specification (hex/CSS color or
            RGB/RGBA tuple) for unstable branch segments.
        lw : float, default 2.0
            Branch line width in points.
        linewidth : float or None, optional
            Alias for ``lw`` overriding branch line width in points when given.
        unstable_ls : str, default "--"
            Line style pattern for unstable branch segments.
        unstable_linestyle : str or None, optional
            Alias for ``unstable_ls`` overriding unstable segment line style.
        mark_bifurcations : bool, default True
            Automatically highlight stability-change transitions with diamond markers.
        bifurcation_color : str, tuple, or None, optional
            Fill/stroke color specification (hex/CSS color or RGB/RGBA tuple)
            for automatically detected bifurcation diamond markers.
        bifurcation_size : float, default 48.0
            Area in ``pt**2`` of automatically placed bifurcation markers.
        label : str or None, optional
            Shorthand legend label replacing ``stable_label`` when provided.
        stable_label : str or None, default "Stable"
            Legend label for solid stable branch segments.
        unstable_label : str or None, default "Unstable"
            Legend label for dashed unstable branch segments.
        alpha : float, default 1.0
            Line opacity in ``[0.0, 1.0]``.
        zorder : int or None, optional
            Drawing order layer for the bifurcation curves and markers.
        legend : bool, str, or None, optional
            Legend placement specifier (such as ``True``, ``"ul"``, or ``"b"``)
            triggering ``ax.legend(...)`` when truthy.
        legend_kw : dict or None, optional
            Extra keyword arguments passed to ``ax.legend(...)``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> r = np.linspace(-1.0, 1.5, 160)
        >>> fig, ax = plt.subplots()
        >>> ax.bifurcation(r, np.zeros_like(r), stable=(r < 0.0), legend="ul")
        >>> pos = r >= 0.0
        >>> ax.bifurcation(r[pos], np.sqrt(r[pos]), stable=np.ones(pos.sum(), dtype=bool))
        >>> ax.format(xlabel="Control parameter ($r$)", ylabel="Equilibrium ($x^*$)")
        >>> assert "<svg" in fig.to_svg()
        """
        eff_lw = float(linewidth) if linewidth is not None else float(lw)
        eff_uls = (
            str(unstable_linestyle)
            if unstable_linestyle is not None
            else str(unstable_ls)
        )
        eff_stable_label = (
            str(label)
            if (label is not None and stable_label == "Stable")
            else (str(stable_label) if stable_label is not None else None)
        )
        eff_unstable_label = str(unstable_label) if unstable_label is not None else None
        self._handle.add_bifurcation(
            self._id,
            x,
            y,
            stable,
            color=_coerce_single_color(color),
            unstable_color=_coerce_single_color(unstable_color),
            linewidth=eff_lw,
            unstable_linestyle=eff_uls,
            mark_bifurcations=bool(mark_bifurcations),
            bifurcation_color=_coerce_single_color(bifurcation_color),
            bifurcation_size=float(bifurcation_size),
            stable_label=eff_stable_label,
            unstable_label=eff_unstable_label,
            alpha=float(alpha),
            zorder=int(zorder) if zorder is not None else None,
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return self

    def trajectory(
        self,
        x: Any,
        y: Any,
        *,
        color: Any = None,
        lw: float = 1.6,
        linewidth: float | None = None,
        ls: str = "-",
        linestyle: str | None = None,
        alpha: float = 0.9,
        arrows: int = 3,
        n_arrows: int | None = None,
        arrow_positions: Any = None,
        arrow_size: float = 7.0,
        start_marker: bool = False,
        end_marker: bool = False,
        label: str | None = None,
        zorder: int | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Plot a NaN-safe phase-space trajectory with arc-length-spaced directional arrows.

        Parameters
        ----------
        x : array-like of float
            1D sequence or NumPy array of horizontal state-space coordinates
            (``NaN`` entries split discontinuous trajectory segments).
        y : array-like of float
            1D sequence or NumPy array of vertical state-space coordinates
            matching ``x`` in length.
        color : str, tuple, or None, optional
            Trajectory stroke and arrowhead color specification (hex/CSS color
            or RGB/RGBA tuple); defaults to the active color cycle.
        lw : float, default 1.6
            Trajectory line width in points.
        linewidth : float or None, optional
            Alias for ``lw`` overriding trajectory line width in points.
        ls : str, default "-"
            Trajectory line style (for example ``"-"``, ``"--"``, ``":"``).
        linestyle : str or None, optional
            Alias for ``ls`` overriding trajectory line style.
        alpha : float, default 0.9
            Stroke and arrowhead opacity in ``[0.0, 1.0]``.
        arrows : int, default 3
            Number of evenly spaced directional arrowheads along the curve.
        n_arrows : int or None, optional
            Alias for ``arrows`` overriding the directional arrowhead count.
        arrow_positions : sequence of float or None, optional
            Optional explicit fractional arc-length positions in ``(0, 1)``
            where directional arrowheads should be placed along the trajectory.
        arrow_size : float, default 7.0
            Directional arrowhead size in points.
        start_marker, end_marker : bool, default False
            Mark the initial and/or terminal point of the trajectory.
        label : str or None, optional
            Legend entry label for this trajectory.
        zorder : int or None, optional
            Drawing order layer for the trajectory and arrowheads.
        legend : bool, str, or None, optional
            Legend placement specifier (such as ``True`` or ``"ur"``) forwarded
            to ``ax.legend(...)`` when truthy.
        legend_kw : dict or None, optional
            Extra keyword arguments passed to ``ax.legend(...)``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 4.0 * np.pi, 200)
        >>> decay = np.exp(-0.12 * t)
        >>> fig, ax = plt.subplots()
        >>> ax.trajectory(decay * np.cos(t), decay * np.sin(t), arrows=4, start_marker=True, end_marker=True)
        >>> ax.format(xlabel="State ($x_1$)", ylabel="State ($x_2$)")
        >>> assert "<svg" in fig.to_svg()
        """
        eff_lw = float(linewidth) if linewidth is not None else float(lw)
        eff_ls = str(linestyle) if linestyle is not None else str(ls)
        eff_n_arrows = int(n_arrows) if n_arrows is not None else int(arrows)
        self._handle.add_trajectory(
            self._id,
            x,
            y,
            color=_coerce_single_color(color),
            linewidth=eff_lw,
            linestyle=eff_ls,
            alpha=float(alpha),
            n_arrows=eff_n_arrows,
            arrow_positions=arrow_positions,
            arrow_size=float(arrow_size),
            start_marker=bool(start_marker),
            end_marker=bool(end_marker),
            label=str(label) if label is not None else None,
            zorder=int(zorder) if zorder is not None else None,
        )
        if legend is not None and legend is not False:
            self._maybe_add_guides(None, legend=legend, legend_kw=legend_kw)
        return self

    def choropleth(
        self,
        geometries: Any,
        values: Any = None,
        **kwargs: Any,
    ) -> Mappable:
        """Draw color-mapped geographic polygons on Cartesian or projected geo axes.

        Supports pure-Rust Natural Earth 110m country choropleths (``country=True``),
        pure-Rust GeoJSON choropleths (GeoJSON string/path + property name),
        GeoDataFrames, and raw polygon rings.

        Parameters
        ----------
        geometries : Mapping, str, Path, GeoDataFrame, or sequence of polygon specs
            Country value mapping/codes (with ``country=True``), GeoJSON string/path,
            GeoDataFrame, or polygon rings.
        values : array-like or str, optional
            Scalar values per geometry, a GeoJSON/GeoDataFrame property name, or
            omitted when ``geometries`` is a country-to-value mapping.
        **kwargs : Any
            Optional ``country``, ``cmap``, ``vmin``, ``vmax``, ``edgecolor``,
            ``edgewidth``, ``alpha``, ``missing_kw``, ``colorbar``, ``colorbar_kw``,
            ``label``, and ``zorder``.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``colorbar(...)``.

        Examples
        --------
        >>> import plotato as plt
        >>> values = {"USA": 82.0, "FRA": 74.0, "NOR": 91.0, "BRA": 66.0, "JPN": 88.0}
        >>> fig, ax = plt.subplots(proj="robinson", refwidth=4.6)
        >>> m = ax.choropleth(values, country=True, cmap="Viridis")
        >>> ax.colorbar(m, loc="b", label="Index ($I$)")
        >>> assert "<svg" in fig.to_svg()
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.choropleth(self, geometries, values, **kwargs)

    def geo_raster(
        self,
        data: Any,
        *,
        extent: Sequence[float] | None = None,
        lon: Any = None,
        lat: Any = None,
        crs: Any = None,
        affine: Sequence[float] | None = None,
        cmap: Any = "Viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        interp: str = "bilinear",
        nodata: float | None = None,
        out_shape: tuple[int, int] = (256, 512),
        alpha: float = 1.0,
        colorbar: Any = False,
        colorbar_kw: dict[str, Any] | None = None,
        label: str | None = None,
        zorder: int | None = None,
        **kwargs: Any,
    ) -> Mappable:
        """Reproject and display a geospatial raster across all 51 built-in projections.

        Accepts a 2D scalar NumPy array, 3D RGB/RGBA NumPy array, ``xarray.DataArray``
        (with automatic lon/lat coordinate, CRS/CF ``grid_mapping``, and nodata detection),
        or a path to a ``.tif``/``.tiff`` GeoTIFF file. Outside-projection, outside-limb,
        and nodata pixels render 100% transparently across SVG, PDF, CPU PNG, and WGPU.

        Parameters
        ----------
        data : 2D/3D array-like, xarray.DataArray, or str/Path
            Scalar raster ``(nrows, ncols)``, RGB/RGBA raster ``(nrows, ncols, 3|4)``,
            ``xarray.DataArray``, or path to a GeoTIFF file.
        extent : tuple of 4 floats, optional
            Source raster bounds ``(xmin, xmax, ymin, ymax)`` in source CRS units
            (degrees for geographic CRS; meters for projected CRS such as UTM, Web
            Mercator, or Polar Stereographic). Supports both ``[-180, 180]`` and
            ``[0, 360]`` longitudes and descending latitude rows.
        lon, lat : 1D array-like, optional
            1D x/longitude and y/latitude coordinate center arrays (in source CRS units)
            used to infer ``extent`` and north-up row orientation when ``extent`` is omitted.
        crs : str, Mapping, or CRS-like, optional
            Source Coordinate Reference System (e.g. ``"EPSG:4326"``, ``"EPSG:32631"``,
            ``"EPSG:3857"``, ``"EPSG:3413"``, ``"EPSG:3031"``, WKT, PROJ4, CF dict, or
            ``pyproj.CRS``). Overrides any CRS embedded in a GeoTIFF or ``xarray.DataArray``.
            Built-in CRSs run single-pass in pure Rust; exotic CRSs use ``pyproj`` when installed.
        affine : sequence of 6 floats, optional
            6-element GDAL/GeoTIFF affine geotransform
            ``[origin_x, px_x, rot_x, origin_y, rot_y, px_y]`` in source CRS units
            (mapping pixel corner ``(col, row)`` via
            ``x = origin_x + col*px_x + row*rot_x``, ``y = origin_y + col*rot_y + row*px_y``).
            Handles north-up, south-up, westward, and rotated/sheared rasters directly.
        cmap : str or Colormap, default "Viridis"
            Colormap name or ``Colormap`` instance mapping scalar raster values
            to RGBA colors (ignored for 3- or 4-channel RGB/RGBA rasters).
        vmin, vmax : float, optional
            Explicit normalization limits for scalar rasters.
        interp : {"bilinear", "nearest"}, default "bilinear"
            Resampling kernel used by the pure-Rust inverse-projection reprojector.
        nodata : float, optional
            Sentinel nodata value masked to transparent alongside ``NaN``/``Inf``.
        out_shape : tuple of (int, int), default (256, 512)
            Output projected raster resolution ``(out_rows, out_cols)``.
        alpha : float, default 1.0
            Global raster opacity in ``[0, 1]``.
        colorbar : bool or str, default False
            If truthy, attach a colorbar (or place at the specified side string).
        colorbar_kw : dict, optional
            Extra keyword arguments forwarded to ``ax.colorbar(...)``.
        label : str, optional
            Optional series label.
        zorder : int, optional
            Drawing layer order.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> lon = np.linspace(-180.0, 180.0, 72)
        >>> lat = np.linspace(-80.0, 80.0, 36)
        >>> LON, LAT = np.meshgrid(lon, lat)
        >>> grid = np.cos(np.deg2rad(2.0 * LAT)) * np.sin(np.deg2rad(LON))
        >>> fig, ax = plt.subplots(proj="robinson", refwidth=4.4)
        >>> m = ax.geo_raster(grid, extent=(-180.0, 180.0, -80.0, 80.0), cmap="Viridis", out_shape=(64, 128))
        >>> ax.colorbar(m, loc="b", label="Field ($Z$)")
        >>> assert "<svg" in fig.to_svg()
        """
        import os

        from . import geo_io as _geo_io

        auto_cbar_label: str | None = None
        detected_extent: tuple[float, float, float, float] | None = None
        detected_nodata: float | None = None
        detected_crs: Any = None
        detected_source_crs: str | None = None
        detected_affine: list[float] | None = None
        detected_rotated = False

        band = kwargs.pop("band", None)
        prefer_rasterio = kwargs.pop("prefer_rasterio", True)

        if isinstance(data, (str, os.PathLike)):
            arr, detected_extent, meta = _geo_io.load_geotiff(
                data,
                band=band,
                prefer_rasterio=bool(prefer_rasterio),
                allow_projected=True,
            )
            detected_nodata = meta.get("nodata")
            detected_crs = meta.get("crs")
            detected_source_crs = meta.get("source_crs")
            detected_rotated = bool(meta.get("is_rotated", False))
            if detected_rotated and meta.get("affine") is not None:
                detected_affine = [float(v) for v in meta["affine"]]
        elif _geo_io._is_xarray_dataarray(data):
            meta_xr = _geo_io.detect_xarray_geo_metadata(
                data,
                orient_lon=(lon is None),
                orient_lat=(lat is None),
                crs=crs,
                affine=affine,
            )
            arr = meta_xr["data"]
            detected_extent = meta_xr["extent"]
            detected_nodata = meta_xr["nodata"]
            detected_crs = meta_xr["crs"]
            detected_source_crs = meta_xr.get("source_crs")
            detected_rotated = bool(meta_xr.get("is_rotated", False))
            if detected_rotated and meta_xr.get("affine") is not None:
                detected_affine = [float(v) for v in meta_xr["affine"]]
            auto_cbar_label = _format_xarray_label(data)
        else:
            arr = np.asarray(data)

        if arr.ndim not in (2, 3):
            raise ValueError(
                f"geo_raster() expects a 2D scalar or 3D RGB/RGBA array, got {arr.ndim}D"
            )

        eff_crs = crs if crs is not None else detected_crs
        eff_is_geo = _geo_io._is_geographic_crs(eff_crs)
        if crs is not None:
            eff_source_crs = _geo_io.parse_builtin_crs(crs)
        elif eff_crs is not None:
            eff_source_crs = (
                detected_source_crs
                if detected_source_crs is not None
                else _geo_io.parse_builtin_crs(eff_crs)
            )
        else:
            eff_source_crs = "EPSG:4326"
        if not eff_is_geo and eff_source_crs == "EPSG:4326":
            eff_source_crs = None

        eff_affine: list[float] | None = None
        if affine is not None:
            if len(affine) != 6:
                raise ValueError(
                    f"affine must have 6 elements [origin_x, px_x, rot_x, origin_y, rot_y, px_y], got {len(affine)}"
                )
            eff_affine = [float(v) for v in affine]
        elif detected_affine is not None:
            eff_affine = detected_affine

        # Infer extent & north-up orientation from explicit 1D lon/lat arrays if given.
        if lon is not None and lat is not None:
            raw_lon = np.asarray(lon, dtype=np.float64).ravel()
            lon_arr = _geo_io._unwrap_lon_centers(raw_lon) if eff_is_geo else raw_lon
            lat_arr = np.asarray(lat, dtype=np.float64).ravel()
            if lon_arr.size < 2 or lat_arr.size < 2:
                raise ValueError("lon and lat arrays must have at least 2 elements")
            if lon_arr[0] > lon_arr[-1]:
                arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
                lon_arr = lon_arr[::-1]
            if lat_arr[0] < lat_arr[-1]:
                arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
                lat_arr = lat_arr[::-1]
            lon_lo, lon_hi = _geo_io._centers_to_extent_1d(lon_arr)
            lat_lo, lat_hi = _geo_io._centers_to_extent_1d(lat_arr)
            detected_extent = (lon_lo, lon_hi, lat_lo, lat_hi)
            eff_affine = None
        elif lon is not None:
            raw_lon = np.asarray(lon, dtype=np.float64).ravel()
            lon_arr = _geo_io._unwrap_lon_centers(raw_lon) if eff_is_geo else raw_lon
            if lon_arr.size < 2:
                raise ValueError("lon array must have at least 2 elements")
            if lon_arr[0] > lon_arr[-1]:
                arr = arr[:, ::-1, ...] if arr.ndim == 3 else arr[:, ::-1]
                lon_arr = lon_arr[::-1]
            lon_lo, lon_hi = _geo_io._centers_to_extent_1d(lon_arr)
            lat_lo, lat_hi = (
                (detected_extent[2], detected_extent[3])
                if detected_extent is not None
                else (-90.0, 90.0)
            )
            detected_extent = (lon_lo, lon_hi, lat_lo, lat_hi)
            eff_affine = None
        elif lat is not None:
            lat_arr = np.asarray(lat, dtype=np.float64).ravel()
            if lat_arr.size < 2:
                raise ValueError("lat array must have at least 2 elements")
            if lat_arr[0] < lat_arr[-1]:
                arr = arr[::-1, :, ...] if arr.ndim == 3 else arr[::-1, :]
                lat_arr = lat_arr[::-1]
            lat_lo, lat_hi = _geo_io._centers_to_extent_1d(lat_arr)
            lon_lo, lon_hi = (
                (detected_extent[0], detected_extent[1])
                if detected_extent is not None
                else (-180.0, 180.0)
            )
            detected_extent = (lon_lo, lon_hi, lat_lo, lat_hi)
            eff_affine = None

        if extent is not None:
            if len(extent) != 4:
                raise ValueError(
                    f"extent must have 4 elements (lon_min, lon_max, lat_min, lat_max), got {len(extent)}"
                )
            lon_min, lon_max, lat_min, lat_max = (float(v) for v in extent)
            if affine is None:
                eff_affine = None
        elif detected_extent is not None:
            lon_min, lon_max, lat_min, lat_max = detected_extent
        else:
            lon_min, lon_max, lat_min, lat_max = (-180.0, 180.0, -90.0, 90.0)

        out_rows, out_cols = int(out_shape[0]), int(out_shape[1])
        if out_rows <= 0 or out_cols <= 0:
            raise ValueError(f"out_shape must be positive, got {out_shape}")

        # Exotic projected CRS (outside pure-Rust built-in set): use pyproj fallback or raise ValueError
        warped_rgba_already_masked = False
        if eff_crs is not None and not eff_is_geo and eff_source_crs is None:
            eff_nd_warp = nodata if nodata is not None else detected_nodata
            if arr.ndim == 3:
                warp_nd: Any = eff_nd_warp
            else:
                warp_nd = (
                    float(eff_nd_warp)
                    if eff_nd_warp is not None
                    and not isinstance(eff_nd_warp, (tuple, list, np.ndarray))
                    and np.isfinite(float(eff_nd_warp))
                    else None
                )
            arr, (lon_min, lon_max, lat_min, lat_max) = (
                _geo_io.warp_raster_to_wgs84_pyproj(
                    arr,
                    crs=eff_crs,
                    extent=(lon_min, lon_max, lat_min, lat_max),
                    affine=eff_affine,
                    interp=str(interp),
                    nodata=warp_nd,
                    out_shape=(out_rows, out_cols),
                    context="geo_raster",
                )
            )
            eff_source_crs = "EPSG:4326"
            eff_affine = None
            if arr.ndim == 3:
                warped_rgba_already_masked = True

        rust_source_crs = (
            eff_source_crs
            if eff_source_crs is not None and eff_source_crs != "EPSG:4326"
            else None
        )

        # 3D RGB / RGBA raster branch
        if arr.ndim == 3:
            if arr.shape[2] not in (3, 4):
                raise ValueError(
                    f"3D geo_raster expects 3 (RGB) or 4 (RGBA) channels, got shape {arr.shape}"
                )
            nrows_im, ncols_im, nch = arr.shape
            if warped_rgba_already_masked and arr.dtype == np.uint8 and nch == 4:
                rgba_u8 = np.ascontiguousarray(arr, dtype=np.uint8)
            else:
                raw_f = arr.astype(np.float64, copy=False)
                invalid_mask = np.any(~np.isfinite(raw_f), axis=2)

                rgb_nodata = nodata if nodata is not None else detected_nodata
                if rgb_nodata is not None:
                    if isinstance(rgb_nodata, (tuple, list, np.ndarray)):
                        nd_vec = np.asarray(rgb_nodata, dtype=np.float64).ravel()
                        if nd_vec.size not in (3, 4):
                            raise ValueError(
                                f"RGB/RGBA nodata sequence must have 3 or 4 values, got {nd_vec.size}"
                            )
                        ch_n = min(nch, nd_vec.size)
                        tol = 1e-6 * np.maximum(np.abs(nd_vec[:ch_n]), 1.0)
                        nd_match = np.all(
                            np.abs(raw_f[:, :, :ch_n] - nd_vec[:ch_n]) <= tol, axis=2
                        )
                        invalid_mask |= nd_match
                    else:
                        nd_scalar = float(rgb_nodata)
                        if np.isfinite(nd_scalar):
                            tol = 1e-6 * max(abs(nd_scalar), 1.0)
                            nd_match = np.all(
                                np.abs(raw_f[:, :, :3] - nd_scalar) <= tol, axis=2
                            )
                            invalid_mask |= nd_match

                if arr.dtype.kind == "f":
                    safe_f = np.where(np.isfinite(raw_f), raw_f, 0.0)
                    rgb_u8 = np.clip(np.round(safe_f * 255.0), 0.0, 255.0).astype(
                        np.uint8
                    )
                else:
                    rgb_u8 = np.clip(arr, 0, 255).astype(np.uint8)
                if nch == 3:
                    rgba_u8 = np.empty((nrows_im, ncols_im, 4), dtype=np.uint8)
                    rgba_u8[:, :, :3] = rgb_u8
                    rgba_u8[:, :, 3] = 255
                else:
                    rgba_u8 = np.array(rgb_u8, dtype=np.uint8, copy=True)
                if np.any(invalid_mask):
                    rgba_u8[invalid_mask] = 0
            self._handle.add_geo_rgba_raster(
                self._id,
                rgba_u8.tobytes(),
                nrows_im,
                ncols_im,
                lon_min=lon_min,
                lon_max=lon_max,
                lat_min=lat_min,
                lat_max=lat_max,
                interp=str(interp),
                out_rows=out_rows,
                out_cols=out_cols,
                alpha=float(alpha),
                label=label,
                zorder=int(zorder) if zorder is not None else None,
                source_crs=rust_source_crs,
                affine=eff_affine,
            )
            mappable = Mappable("Viridis", 0.0, 1.0, self._id)
            self._last_mappable = mappable
            return mappable

        eff_nodata = float(nodata) if nodata is not None else detected_nodata

        # 2D scalar raster branch
        arr_f64 = np.ascontiguousarray(arr, dtype=np.float64)
        arr_for_style = arr_f64
        if eff_nodata is not None and np.isfinite(eff_nodata):
            tol = 1e-12 * max(abs(eff_nodata), 1.0)
            arr_for_style = np.where(
                np.abs(arr_f64 - eff_nodata) <= tol, np.nan, arr_f64
            )

        mappable = self._resolve_2d_style(
            arr_for_style,
            cmap=cmap,
            colormap=kwargs.pop("colormap", None),
            colors=kwargs.pop("colors", None),
            cmap_kw=kwargs.pop("cmap_kw", None),
            sequential=bool(kwargs.pop("sequential", False)),
            cyclic=bool(kwargs.pop("cyclic", False)),
            diverging=kwargs.pop("diverging", None),
            qualitative=bool(kwargs.pop("qualitative", False)),
            norm=kwargs.pop("norm", None),
            norm_kw=kwargs.pop("norm_kw", None),
            levels=kwargs.pop("levels", None),
            values_centers=kwargs.pop("values", None),
            discrete=kwargs.pop("discrete", None),
            vmin=vmin,
            vmax=vmax,
            vcenter=kwargs.pop("vcenter", None),
            robust=kwargs.pop("robust", None),
            symmetric=bool(kwargs.pop("symmetric", False)),
            positive=bool(kwargs.pop("positive", False)),
            negative=bool(kwargs.pop("negative", False)),
            nozero=bool(kwargs.pop("nozero", False)),
            extend=kwargs.pop("extend", None),
            default_discrete=False,
        )
        if auto_cbar_label is not None:
            mappable.cbar_label = auto_cbar_label

        lo, hi = self._handle.add_geo_raster(
            self._id,
            arr_f64,
            lon_min=lon_min,
            lon_max=lon_max,
            lat_min=lat_min,
            lat_max=lat_max,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            interp=str(interp),
            nodata=eff_nodata,
            out_rows=out_rows,
            out_cols=out_cols,
            alpha=float(alpha),
            label=label,
            zorder=int(zorder) if zorder is not None else None,
            source_crs=rust_source_crs,
            affine=eff_affine,
        )
        mappable.vmin = float(lo)
        mappable.vmax = float(hi)
        self._last_mappable = mappable
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return mappable

    def geo_imshow(
        self,
        data: Any,
        *,
        extent: Sequence[float] | None = None,
        lon: Any = None,
        lat: Any = None,
        crs: Any = None,
        affine: Sequence[float] | None = None,
        origin: str = "upper",
        cmap: Any = "Viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        interpolation: str = "bilinear",
        interp: str | None = None,
        nodata: float | None = None,
        out_shape: tuple[int, int] = (256, 512),
        alpha: float = 1.0,
        colorbar: Any = False,
        colorbar_kw: dict[str, Any] | None = None,
        label: str | None = None,
        zorder: int | None = None,
        **kwargs: Any,
    ) -> Mappable:
        """Fast pure-Rust inverse-projection raster warping onto any geographic projection.

        Warps a 2D scalar or 3D RGB/RGBA raster from geographic lon/lat or projected source
        CRS coordinates directly into target map-projection pixels using nearest-neighbor or
        nodata-aware bilinear interpolation, masking outside-limb and nodata pixels
        transparently across SVG, PDF, PNG, and WGPU backends.

        Parameters
        ----------
        data : 2D/3D array-like, xarray.DataArray, or str/Path
            Scalar raster ``(nrows, ncols)``, RGB/RGBA raster ``(nrows, ncols, 3|4)``,
            ``xarray.DataArray``, or path to a GeoTIFF file.
        extent : tuple of 4 floats, optional
            Source bounds ``(lon_min, lon_max, lat_min, lat_max)`` (or projected CRS meters).
        lon, lat : 1D array-like, optional
            1D coordinate center arrays used to infer ``extent`` and row orientation.
        crs : str, Mapping, or CRS-like, optional
            Source Coordinate Reference System (e.g. ``"EPSG:4326"``, ``"EPSG:3857"``,
            ``"EPSG:32631"``, ``"EPSG:3413"``, ``"EPSG:3031"``).
        affine : sequence of 6 floats, optional
            Optional 6-element GDAL/GeoTIFF affine geotransform.
        origin : {"upper", "lower"}, default "upper"
            Row orientation for raw array inputs when ``lat`` is omitted.
        cmap : str or Colormap, default "Viridis"
            Colormap name or ``Colormap`` instance mapping scalar raster values
            to RGBA colors (ignored for 3- or 4-channel RGB/RGBA rasters).
        vmin, vmax : float, optional
            Explicit normalization limits for scalar rasters.
        interpolation : {"bilinear", "nearest"}, default "bilinear"
            Resampling kernel for pure-Rust inverse raster warping.
        interp : {"bilinear", "nearest"}, optional
            Alias overriding ``interpolation`` when provided.
        nodata : float, optional
            Sentinel nodata value masked alongside ``NaN``/``Inf``.
        out_shape : tuple of (int, int), default (256, 512)
            Output projected raster resolution ``(out_rows, out_cols)``.
        alpha : float, default 1.0
            Global raster opacity in ``[0, 1]``.
        colorbar : bool or str, default False
            If truthy, attach a colorbar (or place at the specified side string).
        colorbar_kw : dict, optional
            Extra keyword arguments forwarded to ``ax.colorbar(...)``.
        label : str, optional
            Optional series label.
        zorder : int, optional
            Drawing layer order.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> lon = np.linspace(-180.0, 180.0, 72)
        >>> lat = np.linspace(-80.0, 80.0, 36)
        >>> LON, LAT = np.meshgrid(lon, lat)
        >>> field = np.sin(np.deg2rad(LAT)) * np.cos(np.deg2rad(LON))
        >>> fig, ax = plt.subplots(proj="eqearth", refwidth=4.4)
        >>> m = ax.geo_imshow(field, extent=(-180.0, 180.0, -80.0, 80.0), cmap="RdBu_r", origin="lower", out_shape=(64, 128))
        >>> ax.colorbar(m, loc="b", label=r"Anomaly ($\\Delta T$)")
        >>> assert "<svg" in fig.to_svg()
        """
        import os

        from . import geo_io as _geo_io

        eff_interp = str(interp if interp is not None else interpolation)
        eff_data = data
        if (
            str(origin).strip().lower() == "lower"
            and lat is None
            and affine is None
            and not isinstance(data, (str, os.PathLike))
            and not _geo_io._is_xarray_dataarray(data)
        ):
            arr_in = np.asarray(data)
            if arr_in.ndim in (2, 3):
                eff_data = np.ascontiguousarray(arr_in[::-1, ...])
        return self.geo_raster(
            eff_data,
            extent=extent,
            lon=lon,
            lat=lat,
            crs=crs,
            affine=affine,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interp=eff_interp,
            nodata=nodata,
            out_shape=out_shape,
            alpha=alpha,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            label=label,
            zorder=zorder,
            **kwargs,
        )

    def healpix(
        self,
        values: Any,
        *,
        nest: bool = False,
        ordering: str | None = None,
        rasterize: bool = True,
        out_shape: tuple[int, int] = (256, 512),
        boundary_step: int = 2,
        nodata: float | None = None,
        cmap: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        alpha: float = 1.0,
        edgecolor: Any = None,
        edgecolors: Any = None,
        ec: Any = None,
        linewidth: float | None = None,
        linewidths: float | None = None,
        lw: float | None = None,
        colorbar: Any = False,
        colorbar_kw: dict[str, Any] | None = None,
        label: str | None = None,
        zorder: int | None = None,
        **kwargs: Any,
    ) -> Mappable:
        """Render a native pure-Rust HEALPix spherical pixel map (RING or NESTED ordering).

        Projects a 1D HEALPix map of length ``12 * nside**2`` (power-of-two ``nside``) onto
        any of Plotato's 51 built-in geographic projections using either fast direct pixel
        rasterization (``rasterize=True``) or exact spherical diamond polygon boundaries
        (``rasterize=False``).

        Parameters
        ----------
        values : 1D array-like
            HEALPix map values of length ``12 * nside**2``.
        nest : bool, default False
            If True, interpret pixel indices in NESTED ordering; otherwise RING ordering.
        ordering : {"ring", "nested", "nest"}, optional
            Explicit ordering name overriding ``nest`` when provided.
        rasterize : bool, default True
            When True, rasterize directly via O(1) per-pixel inverse projection (fast even
            for high ``nside``). When False, project each pixel's spherical diamond boundary.
        out_shape : tuple of (int, int), default (256, 512)
            Output raster dimensions ``(out_rows, out_cols)`` when ``rasterize=True``.
        boundary_step : int, default 2
            Subdivision segments per diamond edge when ``rasterize=False``.
        nodata : float, optional
            Sentinel nodata value masked alongside ``NaN``/``Inf``.
        cmap : str or Colormap, optional
            Colormap applied to scalar pixel values.
        vmin, vmax : float, optional
            Explicit colormap normalization bounds.
        alpha : float, default 1.0
            Opacity in ``[0, 1]``.
        edgecolor, edgecolors, ec : color-like, optional
            Cell outline color when ``rasterize=False``.
        linewidth, linewidths, lw : float, optional
            Cell outline width in points when ``rasterize=False``.
        colorbar : bool or str, default False
            If truthy, attach a colorbar (or place at the specified side string).
        colorbar_kw : dict, optional
            Extra keyword arguments forwarded to ``ax.colorbar(...)``.
        label : str, optional
            Optional series label.
        zorder : int, optional
            Drawing layer order.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(42)
        >>> nside = 8
        >>> hpx_values = np.sin(np.linspace(0.0, 6.0 * np.pi, 12 * nside * nside)) + 0.1 * rng.normal(size=12 * nside * nside)
        >>> fig, ax = plt.subplots(proj="moll", refwidth=4.4)
        >>> m = ax.healpix(hpx_values, nest=False, cmap="Plasma", out_shape=(64, 128), colorbar="b", label="Intensity ($I$)")
        >>> assert "<svg" in fig.to_svg()
        """
        eff_nest = bool(nest)
        if ordering is not None:
            ord_norm = str(ordering).strip().lower()
            if ord_norm in ("nested", "nest"):
                eff_nest = True
            elif ord_norm == "ring":
                eff_nest = False
            else:
                raise ValueError(
                    f"healpix ordering must be 'ring' or 'nested', got {ordering!r}"
                )

        vals_arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64).ravel())
        vals_for_style = vals_arr
        eff_nodata = float(nodata) if nodata is not None else None
        if eff_nodata is not None and np.isfinite(eff_nodata):
            tol = 1e-12 * max(abs(eff_nodata), 1.0)
            vals_for_style = np.where(
                np.abs(vals_arr - eff_nodata) <= tol, np.nan, vals_arr
            )

        mappable = self._resolve_2d_style(
            vals_for_style,
            cmap=cmap,
            colormap=kwargs.pop("colormap", None),
            colors=kwargs.pop("colors", None),
            cmap_kw=kwargs.pop("cmap_kw", None),
            sequential=bool(kwargs.pop("sequential", False)),
            cyclic=bool(kwargs.pop("cyclic", False)),
            diverging=kwargs.pop("diverging", None),
            qualitative=bool(kwargs.pop("qualitative", False)),
            norm=kwargs.pop("norm", None),
            norm_kw=kwargs.pop("norm_kw", None),
            levels=kwargs.pop("levels", None),
            values_centers=kwargs.pop("values_centers", None),
            discrete=kwargs.pop("discrete", None),
            vmin=vmin,
            vmax=vmax,
            vcenter=kwargs.pop("vcenter", None),
            robust=kwargs.pop("robust", None),
            symmetric=bool(kwargs.pop("symmetric", False)),
            positive=bool(kwargs.pop("positive", False)),
            negative=bool(kwargs.pop("negative", False)),
            nozero=bool(kwargs.pop("nozero", False)),
            extend=kwargs.pop("extend", None),
            default_discrete=False,
        )

        raw_ec = (
            edgecolor
            if edgecolor is not None
            else (edgecolors if edgecolors is not None else ec)
        )
        resolved_ec: str | None = None
        if raw_ec is not None:
            if isinstance(raw_ec, str):
                s_ec = raw_ec.strip()
                if s_ec and s_ec.lower() not in ("none", "transparent", "face"):
                    resolved_ec = _coerce_single_color(s_ec) or s_ec
            else:
                resolved_ec = _coerce_single_color(raw_ec)
                if resolved_ec is not None and resolved_ec.strip().lower() in (
                    "none",
                    "transparent",
                ):
                    resolved_ec = None

        raw_lw = (
            linewidth
            if linewidth is not None
            else (linewidths if linewidths is not None else lw)
        )
        resolved_lw = float(raw_lw) if raw_lw is not None else None
        out_rows, out_cols = int(out_shape[0]), int(out_shape[1])

        lo, hi = self._handle.add_healpix(
            self._id,
            vals_arr,
            nest=eff_nest,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            rasterize=bool(rasterize),
            out_rows=out_rows,
            out_cols=out_cols,
            boundary_step=max(1, int(boundary_step)),
            nodata=eff_nodata,
            alpha=float(alpha),
            edgecolor=resolved_ec,
            linewidth=resolved_lw,
            label=label,
            zorder=int(zorder) if zorder is not None else None,
        )
        mappable.vmin = float(lo)
        mappable.vmax = float(hi)
        self._last_mappable = mappable
        self.collections.append(mappable)
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return mappable

    def geo_mesh(
        self,
        cell_vertices: Any,
        values: Any = None,
        *,
        mesh_type: str | None = None,
        triangles: Any = None,
        nest: bool = False,
        ordering: str | None = None,
        rasterize: bool = True,
        out_shape: tuple[int, int] = (256, 512),
        boundary_step: int = 2,
        nodata: float | None = None,
        cmap: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        alpha: float = 1.0,
        edgecolor: Any = None,
        edgecolors: Any = None,
        ec: Any = None,
        linewidth: float | None = None,
        linewidths: float | None = None,
        lw: float | None = None,
        colorbar: Any = False,
        colorbar_kw: dict[str, Any] | None = None,
        label: str | None = None,
        zorder: int | None = None,
        **kwargs: Any,
    ) -> Mappable:
        """Render an unstructured spherical polygon or cell mesh on geographic axes.

        Supports MPAS/Voronoi polygonal meshes, ICON/triangular meshes (per-face or
        per-vertex values), H3 hexagonal grids, and HEALPix maps in pure Rust with
        automatic antimeridian splitting, orthographic horizon clipping, and
        degenerate-cell filtering across SVG, PDF, PNG, and WGPU backends.

        Parameters
        ----------
        cell_vertices : sequence, ndarray, or tuple
            Unstructured cell geometry in any of these formats:
            - Ragged sequence of cell polygon rings ``[[(lon, lat), ...], ...]``
              (MPAS/Voronoi pentagons/hexagons, H3 hexagons, arbitrary polygons).
            - 3D array of shape ``(n_cells, max_verts, 2)`` (NaN-padded or fixed-N,
              e.g. ``(N, 3, 2)`` ICON triangles or ``(N, 6, 2)`` H3 hexagons).
            - Flat CSR 3-tuple ``(lons, lats, cell_offsets)`` for zero-overhead meshes.
            - Triangular mesh tuple ``(lons, lats, triangles)`` (or pass ``triangles=``
              with ``cell_vertices=(lons, lats)``) for ``mesh_type="tri_mesh"`` / ``"icon"``.
            - 1D HEALPix pixel array when ``mesh_type="healpix"`` and ``values`` is None.
            - Sequence of H3 index strings when ``mesh_type="h3_hex"`` (requires ``h3``).
        values : 1D array-like, optional
            Per-cell scalar values (or per-vertex values for triangular meshes).
            Non-finite (``NaN``) cells are skipped cleanly.
        mesh_type : {"voronoi", "mpas", "tri_mesh", "icon", "h3_hex", "healpix"}, optional
            Optional explicit mesh family hint.
        triangles : 2D integer array-like of shape (n_tris, 3), optional
            Triangle vertex indices when passing ``cell_vertices=(lons, lats)``.
        nest : bool, default False
            HEALPix NESTED ordering flag when ``mesh_type="healpix"``.
        ordering : {"ring", "nested"}, optional
            Explicit HEALPix ordering when ``mesh_type="healpix"``.
        rasterize : bool, default True
            HEALPix rasterization mode when ``mesh_type="healpix"``.
        out_shape : tuple of (int, int), default (256, 512)
            HEALPix output raster resolution when ``mesh_type="healpix"``.
        boundary_step : int, default 2
            HEALPix polygon edge subdivision when ``rasterize=False``.
        nodata : float, optional
            Sentinel nodata value masked alongside ``NaN``/``Inf``.
        cmap : str or Colormap, optional
            Colormap name or ``Colormap`` instance mapping per-cell or
            per-vertex scalar values to polygon fill colors.
        vmin, vmax : float, optional
            Explicit colormap normalization bounds.
        alpha : float, default 1.0
            Cell fill opacity in ``[0, 1]``.
        edgecolor, edgecolors, ec : str, tuple, or None, optional
            Optional cell outline stroke color specification (CSS/hex name or
            RGB/RGBA tuple) drawn around each projected mesh polygon.
        linewidth, linewidths, lw : float, optional
            Optional cell outline stroke width in points.
        colorbar : bool or str, default False
            If truthy, attach a colorbar (or place at the specified side string).
        colorbar_kw : dict, optional
            Extra keyword arguments forwarded to ``ax.colorbar(...)``.
        label : str, optional
            Optional series label.
        zorder : int, optional
            Drawing layer order.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> cells = [
        ...     [(-30.0, 10.0), (0.0, 10.0), (0.0, 35.0), (-30.0, 35.0)],
        ...     [(0.0, 10.0), (30.0, 10.0), (30.0, 35.0), (0.0, 35.0)],
        ...     [(-15.0, 35.0), (15.0, 35.0), (15.0, 58.0), (-15.0, 58.0)],
        ... ]
        >>> vals = np.array([14.2, 21.8, 9.5])
        >>> fig, ax = plt.subplots(proj="robinson", refwidth=4.4)
        >>> m = ax.geo_mesh(cells, vals, cmap="Viridis", edgecolor="white", lw=0.6)
        >>> ax.colorbar(m, loc="b", label="Flux ($F$)")
        >>> assert "<svg" in fig.to_svg()
        """
        mt = str(mesh_type).strip().lower() if mesh_type is not None else ""
        if mt in ("healpix", "hpx"):
            hpx_vals = values if values is not None else cell_vertices
            return self.healpix(
                hpx_vals,
                nest=nest,
                ordering=ordering,
                rasterize=rasterize,
                out_shape=out_shape,
                boundary_step=boundary_step,
                nodata=nodata,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                alpha=alpha,
                edgecolor=edgecolor,
                edgecolors=edgecolors,
                ec=ec,
                linewidth=linewidth,
                linewidths=linewidths,
                lw=lw,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                label=label,
                zorder=zorder,
                **kwargs,
            )

        if values is None:
            raise ValueError(
                "geo_mesh() requires `values` for polygonal/triangular meshes"
            )

        vals_arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64).ravel())
        eff_nodata = float(nodata) if nodata is not None else None
        if eff_nodata is not None and np.isfinite(eff_nodata):
            tol = 1e-12 * max(abs(eff_nodata), 1.0)
            vals_arr = np.where(np.abs(vals_arr - eff_nodata) <= tol, np.nan, vals_arr)

        mappable = self._resolve_2d_style(
            vals_arr,
            cmap=cmap,
            colormap=kwargs.pop("colormap", None),
            colors=kwargs.pop("colors", None),
            cmap_kw=kwargs.pop("cmap_kw", None),
            sequential=bool(kwargs.pop("sequential", False)),
            cyclic=bool(kwargs.pop("cyclic", False)),
            diverging=kwargs.pop("diverging", None),
            qualitative=bool(kwargs.pop("qualitative", False)),
            norm=kwargs.pop("norm", None),
            norm_kw=kwargs.pop("norm_kw", None),
            levels=kwargs.pop("levels", None),
            values_centers=kwargs.pop("values_centers", None),
            discrete=kwargs.pop("discrete", None),
            vmin=vmin,
            vmax=vmax,
            vcenter=kwargs.pop("vcenter", None),
            robust=kwargs.pop("robust", None),
            symmetric=bool(kwargs.pop("symmetric", False)),
            positive=bool(kwargs.pop("positive", False)),
            negative=bool(kwargs.pop("negative", False)),
            nozero=bool(kwargs.pop("nozero", False)),
            extend=kwargs.pop("extend", None),
            default_discrete=False,
        )

        raw_ec = (
            edgecolor
            if edgecolor is not None
            else (edgecolors if edgecolors is not None else ec)
        )
        resolved_ec: str | None = None
        if raw_ec is not None:
            if isinstance(raw_ec, str):
                s_ec = raw_ec.strip()
                if s_ec and s_ec.lower() not in ("none", "transparent", "face"):
                    resolved_ec = _coerce_single_color(s_ec) or s_ec
            else:
                resolved_ec = _coerce_single_color(raw_ec)
                if resolved_ec is not None and resolved_ec.strip().lower() in (
                    "none",
                    "transparent",
                ):
                    resolved_ec = None

        raw_lw = (
            linewidth
            if linewidth is not None
            else (linewidths if linewidths is not None else lw)
        )
        resolved_lw = float(raw_lw) if raw_lw is not None else None
        eff_zorder = int(zorder) if zorder is not None else None

        # 1. Triangular spherical mesh path (ICON / tri_mesh)
        is_tri_tuple = (
            isinstance(cell_vertices, tuple)
            and len(cell_vertices) == 3
            and np.asarray(cell_vertices[2]).ndim == 2
            and np.asarray(cell_vertices[2]).shape[1] == 3
        )
        if triangles is not None or is_tri_tuple:
            if is_tri_tuple:
                t_lons = np.ascontiguousarray(
                    np.asarray(cell_vertices[0], dtype=np.float64).ravel()
                )
                t_lats = np.ascontiguousarray(
                    np.asarray(cell_vertices[1], dtype=np.float64).ravel()
                )
                t_tris = np.ascontiguousarray(
                    np.asarray(cell_vertices[2], dtype=np.int64)
                )
            else:
                if (
                    not isinstance(cell_vertices, (tuple, list))
                    or len(cell_vertices) != 2
                ):
                    raise ValueError(
                        "geo_mesh() with triangles= expects cell_vertices=(lons, lats)"
                    )
                t_lons = np.ascontiguousarray(
                    np.asarray(cell_vertices[0], dtype=np.float64).ravel()
                )
                t_lats = np.ascontiguousarray(
                    np.asarray(cell_vertices[1], dtype=np.float64).ravel()
                )
                t_tris = np.ascontiguousarray(np.asarray(triangles, dtype=np.int64))
            lo, hi = self._handle.add_geo_trimesh(
                self._id,
                t_lons,
                t_lats,
                t_tris,
                vals_arr,
                colormap=mappable.colormap,
                vmin=mappable.vmin,
                vmax=mappable.vmax,
                alpha=float(alpha),
                edgecolor=resolved_ec,
                linewidth=resolved_lw,
                label=label,
                zorder=eff_zorder,
            )
            mappable.vmin = float(lo)
            mappable.vmax = float(hi)
            self._last_mappable = mappable
            self.collections.append(mappable)
            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
            )
            return mappable

        # 2. Optional H3 index strings (when user passes H3 cell IDs with `h3` installed)
        if (
            mt in ("h3", "h3_hex")
            and isinstance(cell_vertices, Sequence)
            and not isinstance(cell_vertices, (str, bytes))
            and len(cell_vertices) > 0
            and isinstance(cell_vertices[0], str)
        ):
            try:
                import h3 as _h3  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Passing H3 index strings to geo_mesh(mesh_type='h3_hex') requires the "
                    "optional `h3` package, or pass precomputed hex vertices `(n_cells, 6, 2)`."
                ) from exc
            boundary_fn = getattr(_h3, "cell_to_boundary", None) or getattr(
                _h3, "h3_to_geo_boundary", None
            )
            if boundary_fn is None:
                raise RuntimeError("Installed `h3` package lacks cell_to_boundary")
            cell_vertices = [
                [(float(lon), float(lat)) for lat, lon in boundary_fn(cid)]
                for cid in cell_vertices
            ]

        # 3. Direct flat CSR tuple: (lons, lats, cell_offsets)
        if (
            isinstance(cell_vertices, tuple)
            and len(cell_vertices) == 3
            and np.asarray(cell_vertices[2]).ndim == 1
        ):
            csr_lons = np.ascontiguousarray(
                np.asarray(cell_vertices[0], dtype=np.float64).ravel()
            )
            csr_lats = np.ascontiguousarray(
                np.asarray(cell_vertices[1], dtype=np.float64).ravel()
            )
            csr_offsets = [int(v) for v in np.asarray(cell_vertices[2]).ravel()]
        else:
            # 4. 3D array (n_cells, max_verts, 2) or ragged list of polygon rings
            flat_lons: list[float] = []
            flat_lats: list[float] = []
            csr_offsets = [0]
            if isinstance(cell_vertices, np.ndarray) and cell_vertices.ndim == 3:
                if cell_vertices.shape[2] != 2:
                    raise ValueError(
                        f"3D cell_vertices must have shape (n_cells, max_verts, 2), got {cell_vertices.shape}"
                    )
                arr3 = np.asarray(cell_vertices, dtype=np.float64)
                n_cells, max_v, _ = arr3.shape
                for ci in range(n_cells):
                    ring = arr3[ci]
                    valid = np.isfinite(ring[:, 0]) & np.isfinite(ring[:, 1])
                    if np.all(valid):
                        flat_lons.extend(ring[:, 0].tolist())
                        flat_lats.extend(ring[:, 1].tolist())
                    else:
                        valid_pts = ring[valid]
                        flat_lons.extend(valid_pts[:, 0].tolist())
                        flat_lats.extend(valid_pts[:, 1].tolist())
                    csr_offsets.append(len(flat_lons))
            else:
                for ring_raw in cell_vertices:
                    ring_arr = np.asarray(ring_raw, dtype=np.float64)
                    if ring_arr.ndim != 2 or ring_arr.shape[1] < 2:
                        raise ValueError(
                            f"Each cell ring must have shape (n_verts, 2), got {ring_arr.shape}"
                        )
                    valid = np.isfinite(ring_arr[:, 0]) & np.isfinite(ring_arr[:, 1])
                    pts = ring_arr[valid]
                    flat_lons.extend(pts[:, 0].tolist())
                    flat_lats.extend(pts[:, 1].tolist())
                    csr_offsets.append(len(flat_lons))
            csr_lons = np.asarray(flat_lons, dtype=np.float64)
            csr_lats = np.asarray(flat_lats, dtype=np.float64)

        lo, hi = self._handle.add_geo_mesh(
            self._id,
            csr_lons,
            csr_lats,
            csr_offsets,
            vals_arr,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            alpha=float(alpha),
            edgecolor=resolved_ec,
            linewidth=resolved_lw,
            label=label,
            zorder=eff_zorder,
        )
        mappable.vmin = float(lo)
        mappable.vmax = float(hi)
        self._last_mappable = mappable
        self.collections.append(mappable)
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return mappable

    def hillshade(
        self,
        elevation: Any,
        *,
        cmap: Any = "topo_hypsometric",
        azdeg: float = 315.0,
        altdeg: float = 45.0,
        multidirectional: bool = True,
        lights: Sequence[Sequence[float]] | None = None,
        lightsource: Any = None,
        vert_exag: float = 1.0,
        dx: float = 1.0,
        dy: float = 1.0,
        blend_mode: str = "soft",
        fraction: float = 1.0,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Any = None,
        extent: Sequence[float] | None = None,
        lon: Any = None,
        lat: Any = None,
        crs: Any = None,
        affine: Sequence[float] | None = None,
        origin: str = "upper",
        interp: str = "bilinear",
        nodata: float | None = None,
        out_shape: tuple[int, int] = (256, 512),
        alpha: float = 1.0,
        colorbar: Any = False,
        colorbar_kw: dict[str, Any] | None = None,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Mappable:
        """Render pure-Rust single-source or Swiss multi-directional terrain hillshading.

        Works seamlessly on both regular 2D Cartesian axes and projected Geo axes across
        all 51 built-in projections. When paired with a curated split hypsometric colormap
        (``"topo_hypsometric"``, ``"swiss_relief"``, ``"ocean_bathy"``, ``"etopo_editorial"``)
        over data spanning sea level (``0 m``), automatically anchors colors with
        ``SeaLevelNorm(0.0)`` for a crisp shoreline discontinuity.

        Parameters
        ----------
        elevation : 2D array-like or xarray.DataArray
            Elevation / bathymetry grid ``(nrows, ncols)``.
        cmap : str, Colormap, or None, default "topo_hypsometric"
            Colormap draped beneath the shaded relief. Pass ``None`` for pure monochrome relief.
        azdeg : float, default 315.0
            Primary light azimuth in degrees clockwise from North (``315`` = NW).
        altdeg : float, default 45.0
            Solar altitude angle above horizon in degrees (``0`` to ``90``).
        multidirectional : bool, default True
            Enable Swiss-style 4-azimuth multi-directional shaded relief (``False`` selects
            single-source Horn 1981 illumination).
        lights : sequence of (azdeg, altdeg, weight), optional
            Explicit weighted directional lights overriding single/Swiss defaults.
        lightsource : LightSource, optional
            Preconfigured ``plotato.LightSource`` instance (overrides ``azdeg``, ``altdeg``,
            ``multidirectional``, ``lights``, and HSV blend limits).
        vert_exag : float, default 1.0
            Vertical exaggeration multiplier applied to terrain gradients.
        dx, dy : float, default 1.0
            Horizontal cell spacing along X (East) and Y (North).
        blend_mode : {"hsv", "overlay", "soft", "multiply"}, default "soft"
            Compositing blend mode combining terrain shading with hypsometric color.
        fraction : float, default 1.0
            Shading contrast intensity (``0.0`` = unshaded, ``1.0`` = full relief).
        vmin, vmax : float, optional
            Explicit elevation bounds for colormap normalization.
        norm : Norm, str, or dict, optional
            Explicit color normalization (e.g. ``SeaLevelNorm(0.0)`` or ``TwoSlopeNorm(0.0)``).
        extent : tuple of 4 floats, optional
            Spatial extent ``(xmin, xmax, ymin, ymax)``.
        lon, lat : 1D array-like, optional
            Optional 1D coordinate arrays used to infer extent and north-up row orientation.
        crs : str, Mapping, or CRS-like, optional
            Source Coordinate Reference System (e.g. ``"EPSG:4326"``, ``"EPSG:3857"``,
            WKT, PROJ4, CF mapping, or ``pyproj.CRS``) when warping onto a Geo axes.
        affine : sequence of 6 floats, optional
            Optional 6-element GDAL/GeoTIFF affine geotransform
            ``[origin_x, px_x, rot_x, origin_y, rot_y, px_y]`` in source CRS units.
        origin : {"upper", "lower"}, default "upper"
            Row orientation of ``elevation`` (``"upper"`` = north-up DEM).
        interp : {"bilinear", "nearest"}, default "bilinear"
            Resampling filter.
        nodata : float, optional
            Sentinel nodata value masked transparently alongside ``NaN``/``Inf``.
        out_shape : tuple of (int, int), default (256, 512)
            Reprojected raster resolution on Geo axes.
        alpha : float, default 1.0
            Global opacity in ``[0, 1]``.
        colorbar : bool or str, default False
            If truthy, attach a colorbar synced with the elevation colormap and sea-level norm.
        colorbar_kw : dict, optional
            Extra keyword arguments forwarded to ``ax.colorbar(...)``.
        label : str, optional
            Optional series label.
        zorder : int, optional
            Drawing layer order.

        Returns
        -------
        Mappable
            Color-mapped handle usable with ``ax.colorbar(m)`` or ``fig.colorbar(m)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-3.0, 3.0, 64)
        >>> y = np.linspace(-3.0, 3.0, 64)
        >>> X, Y = np.meshgrid(x, y)
        >>> dem = 2400.0 * np.exp(-0.4 * (X ** 2 + Y ** 2)) - 400.0
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> m = ax.hillshade(dem, cmap="topo_hypsometric", vert_exag=2.0, blend_mode="soft")
        >>> ax.colorbar(m, loc="r", label="Elevation ($z$, m)")
        >>> assert "<svg" in fig.to_svg()
        """
        from . import geo_io as _geo_io
        from .norms import SeaLevelNorm
        from .terrain import _coerce_lights, _coerce_origin_lower

        auto_cbar_label: str | None = None
        detected_extent: tuple[float, float, float, float] | None = None
        detected_nodata: float | None = None
        detected_source_crs: str | None = None
        detected_affine: list[float] | None = None

        if _geo_io._is_xarray_dataarray(elevation):
            meta_xr = _geo_io.detect_xarray_geo_metadata(
                elevation,
                orient_lon=(lon is None),
                orient_lat=(lat is None),
                crs=crs,
                affine=affine,
            )
            arr = np.asarray(meta_xr["data"], dtype=np.float64)
            detected_extent = meta_xr["extent"]
            detected_nodata = meta_xr["nodata"]
            detected_source_crs = meta_xr.get("source_crs")
            if meta_xr.get("is_rotated") and meta_xr.get("affine") is not None:
                detected_affine = [float(v) for v in meta_xr["affine"]]
            auto_cbar_label = _format_xarray_label(elevation)
        else:
            arr = np.asarray(elevation, dtype=np.float64)

        if arr.ndim != 2:
            raise ValueError(
                f"hillshade() expects a 2D elevation array, got {arr.ndim}D"
            )

        origin_lower = _coerce_origin_lower(origin)

        if lon is not None and lat is not None:
            lon_arr = np.asarray(lon, dtype=np.float64).ravel()
            lat_arr = np.asarray(lat, dtype=np.float64).ravel()
            if lon_arr.size < 2 or lat_arr.size < 2:
                raise ValueError("lon and lat arrays must have at least 2 elements")
            if lon_arr[0] > lon_arr[-1]:
                arr = arr[:, ::-1]
                lon_arr = lon_arr[::-1]
            if lat_arr[0] < lat_arr[-1]:
                arr = arr[::-1, :]
                lat_arr = lat_arr[::-1]
                origin_lower = False
            lon_lo, lon_hi = _geo_io._centers_to_extent_1d(lon_arr)
            lat_lo, lat_hi = _geo_io._centers_to_extent_1d(lat_arr)
            detected_extent = (lon_lo, lon_hi, lat_lo, lat_hi)

        eff_extent: list[float] | None = None
        if extent is not None:
            if len(extent) != 4:
                raise ValueError(
                    f"extent must have 4 elements (xmin, xmax, ymin, ymax), got {len(extent)}"
                )
            eff_extent = [float(v) for v in extent]
        elif detected_extent is not None:
            eff_extent = [float(v) for v in detected_extent]

        eff_affine: list[float] | None = None
        if affine is not None:
            if len(affine) != 6:
                raise ValueError(f"affine must have 6 elements, got {len(affine)}")
            eff_affine = [float(v) for v in affine]
        elif detected_affine is not None:
            eff_affine = detected_affine

        eff_source_crs = (
            _geo_io.parse_builtin_crs(crs) if crs is not None else detected_source_crs
        )
        rust_source_crs = (
            eff_source_crs
            if eff_source_crs is not None and eff_source_crs != "EPSG:4326"
            else None
        )

        eff_az = float(azdeg)
        eff_alt = float(altdeg)
        eff_multi = bool(multidirectional)
        eff_lights = _coerce_lights(lights)
        hsv_min_val, hsv_max_val, hsv_min_sat, hsv_max_sat = 0.0, 1.0, 1.0, 0.0
        if lightsource is not None:
            eff_az = float(getattr(lightsource, "azdeg", eff_az))
            eff_alt = float(getattr(lightsource, "altdeg", eff_alt))
            eff_multi = bool(getattr(lightsource, "multidirectional", eff_multi))
            ls_lights = getattr(lightsource, "lights", None)
            eff_lights = _coerce_lights(ls_lights) if ls_lights is not None else None
            hsv_min_val = float(getattr(lightsource, "hsv_min_val", 0.0))
            hsv_max_val = float(getattr(lightsource, "hsv_max_val", 1.0))
            hsv_min_sat = float(getattr(lightsource, "hsv_min_sat", 1.0))
            hsv_max_sat = float(getattr(lightsource, "hsv_max_sat", 0.0))

        eff_cmap: str | None
        if cmap is None or (isinstance(cmap, str) and not cmap.strip()):
            eff_cmap = None
        else:
            eff_cmap = self._register_cmap(cmap)

        eff_norm = norm
        norm_spec = (
            eff_norm.to_plotato_spec()
            if eff_norm is not None and hasattr(eff_norm, "to_plotato_spec")
            else eff_norm
        )
        eff_vmin = vmin
        eff_vmax = vmax
        if eff_norm is not None:
            if eff_vmin is None and getattr(eff_norm, "vmin", None) is not None:
                eff_vmin = float(eff_norm.vmin)
            if eff_vmax is None and getattr(eff_norm, "vmax", None) is not None:
                eff_vmax = float(eff_norm.vmax)

        eff_nodata = float(nodata) if nodata is not None else detected_nodata
        out_rows, out_cols = int(out_shape[0]), int(out_shape[1])

        arr_c = np.ascontiguousarray(arr, dtype=np.float64)
        lo, hi = self._handle.add_hillshade(
            self._id,
            arr_c,
            colormap=eff_cmap,
            vmin=eff_vmin,
            vmax=eff_vmax,
            color_norm=norm_spec,
            azdeg=eff_az,
            altdeg=eff_alt,
            multidirectional=eff_multi,
            lights=eff_lights,
            blend_mode=str(blend_mode),
            vert_exag=float(vert_exag),
            dx=float(dx),
            dy=float(dy),
            fraction=float(fraction),
            extent=eff_extent,
            origin_lower=origin_lower,
            interp=str(interp),
            nodata=eff_nodata,
            out_rows=out_rows,
            out_cols=out_cols,
            alpha=float(alpha),
            label=label,
            zorder=int(zorder) if zorder is not None else None,
            source_crs=rust_source_crs,
            affine=eff_affine,
            hsv_min_val=hsv_min_val,
            hsv_max_val=hsv_max_val,
            hsv_min_sat=hsv_min_sat,
            hsv_max_sat=hsv_max_sat,
        )

        # On 2D Cartesian axes with an explicit spatial extent and unshared y-axis
        # (e.g. `subplots(..., sharey=False)` or single subplot), auto-apply `ylim`
        # from `extent` unless the user already fixed y-limits so callers do not
        # need to pass `ylim` manually.
        if (
            eff_extent is not None
            and not self._is_geo_projection()
            and not self._user_ylim
        ):
            fig_obj = self._figure
            sharey_unshared = (
                fig_obj is None
                or len(fig_obj._axes) <= 1
                or fig_obj.get_axis_sharing()[1] == 0
            )
            if sharey_unshared:
                y0_e, y1_e = float(eff_extent[2]), float(eff_extent[3])
                if np.isfinite(y0_e) and np.isfinite(y1_e) and y0_e != y1_e:
                    ylim_kw: dict[str, Any] = {
                        "ylim": (min(y0_e, y1_e), max(y0_e, y1_e))
                    }
                    if y0_e > y1_e and not self._user_invert_y:
                        self._invert_y = True
                        ylim_kw["invert_y"] = True
                    self._handle.format_axes(self._id, **ylim_kw)

        # Mirror auto-selected SeaLevelNorm on the returned Mappable for colorbar parity.
        mappable_norm = eff_norm
        if (
            mappable_norm is None
            and eff_cmap is not None
            and eff_cmap.lower().rstrip("_rs")
            in {"topo_hypsometric", "swiss_relief", "ocean_bathy", "etopo_editorial"}
            and lo < 0.0
            and hi > 0.0
        ):
            mappable_norm = SeaLevelNorm(0.0, vmin=float(lo), vmax=float(hi))

        mappable = Mappable(
            eff_cmap if eff_cmap is not None else "Greys",
            float(lo),
            float(hi),
            self._id,
            norm=mappable_norm,
        )
        if auto_cbar_label is not None:
            mappable.cbar_label = auto_cbar_label
        self._last_mappable = mappable
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
        )
        return mappable

    def geo_vector(
        self,
        source: Any,
        *,
        layer: str | None = None,
        crs: Any = None,
        facecolor: Any = None,
        edgecolor: Any = None,
        linewidth: float = 0.8,
        alpha: float | None = None,
        color: Any = None,
        size: float = 24.0,
        marker: str = "o",
        column: str | None = None,
        cmap: Any = "Viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        missing_color: Any = None,
        colorbar: Any = False,
        colorbar_kw: dict[str, Any] | None = None,
        label: str | None = None,
        zorder: int | None = None,
        **kwargs: Any,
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

        def _coerce_hex(col_val: Any) -> str | None:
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

        def _iter_atomic_geoms(geom: Any) -> list[dict[str, Any]]:
            if not isinstance(geom, Mapping):
                return []
            gt = geom.get("type")
            if gt == "GeometryCollection":
                out_g: list[dict[str, Any]] = []
                for sub in geom.get("geometries", []):
                    out_g.extend(_iter_atomic_geoms(sub))
                return out_g
            return [dict(geom)]

        poly_features: list[dict[str, Any]] = []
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

        return self

    def geojson(
        self,
        source: Any,
        *,
        layer: str | None = None,
        crs: Any = None,
        facecolor: Any = None,
        edgecolor: Any = None,
        linewidth: float = 0.8,
        alpha: float | None = None,
        color: Any = None,
        size: float = 24.0,
        marker: str = "o",
        column: str | None = None,
        cmap: Any = "Viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        missing_color: Any = None,
        colorbar: Any = False,
        colorbar_kw: dict[str, Any] | None = None,
        label: str | None = None,
        zorder: int | None = None,
        **kwargs: Any,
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
        return self

    def add_basemap(
        self,
        provider: str = "osm",
        *,
        zoom: int | str = "auto",
        extent: tuple[float, float, float, float] | None = None,
        target_px: int = 768,
        max_tiles: int = 64,
        cache_dir: Any = None,
        use_cache: bool = True,
        tile_fetcher: Any = None,
        timeout: float = 10.0,
        user_agent: str = "plotato-basemaps/0.9 (+https://github.com/cvanelteren/plotato)",
        out_shape: tuple[int, int] = (384, 512),
        interpolation: str = "bilinear",
        alpha: float = 1.0,
        zorder: int | None = 0,
        attribution: bool | str = True,
        attribution_kw: Mapping[str, Any] | None = None,
    ) -> Mappable:
        """Fetch, cache, stitch, and warp a slippy web-tile basemap onto this `GeoAxes`.

        Automatically selects an appropriate XYZ tile zoom level from the axes'
        geographic extent (`zoom="auto"`), reads and writes tiles in a local disk
        cache (`~/.cache/plotato/tiles` or `PLOTATO_TILE_CACHE_DIR`), stitches the
        tiles into an `EPSG:3857` RGBA mosaic, and warps it onto the target CRS via
        Plotato's pure-Rust `geo_imshow` engine.

        Parameters
        ----------
        provider : str, default "osm"
            Built-in provider name (`"osm"`, `"carto_positron"`, `"carto_dark"`,
            `"carto_voyager"`, `"esri_imagery"`, `"esri_topo"`, `"opentopomap"`)
            or custom `{z}/{x}/{y}` URL template string.
        zoom : int or "auto", default "auto"
            Explicit slippy tile zoom level or `"auto"` to match `target_px`.
        extent : tuple[float, float, float, float], optional
            Geographic bounds `(lon_min, lon_max, lat_min, lat_max)` in WGS84 degrees.
        target_px : int, default 768
            Target horizontal mosaic width in pixels when `zoom="auto"`.
        max_tiles : int, default 64
            Safety ceiling on tile count when `zoom="auto"`.
        cache_dir : str or os.PathLike, optional
            Override directory path for persistent local disk caching of fetched slippy map tiles.
        use_cache : bool, default True
            Enable persistent disk caching of fetched tiles.
        tile_fetcher : Callable[[int, int, int, str], bytes], optional
            Pluggable `(z, x, y, url) -> bytes` callback for offline or mock tiles.
        timeout : float, default 10.0
            HTTP timeout in seconds when using the default tile fetcher.
        user_agent : str, optional
            HTTP `User-Agent` header for tile requests.
        out_shape : tuple[int, int], default (384, 512)
            Output projected raster resolution `(out_rows, out_cols)`.
        interpolation : {"bilinear", "nearest"}, default "bilinear"
            Resampling kernel for pure-Rust `EPSG:3857` warping.
        alpha : float, default 1.0
            Global basemap opacity in `[0, 1]`.
        zorder : int, optional
            Drawing layer order (default `0`).
        attribution : bool or str, default True
            Display provider attribution (`True`), custom text, or disable (`False`).
        attribution_kw : Mapping[str, Any], optional
            Extra keyword arguments passed to `ax.text(...)` for attribution styling.

        Returns
        -------
        Mappable
            Mappable returned by `geo_imshow(...)` with `.basemap_info` metadata.

        Examples
        --------
        >>> import io
        >>> import numpy as np
        >>> from PIL import Image
        >>> import plotato as plt
        >>> def mock_tile(z: int, x: int, y: int, url: str) -> bytes:
        ...     arr = np.full((64, 64, 4), [224, 234, 244, 255], dtype=np.uint8)
        ...     buf = io.BytesIO()
        ...     Image.fromarray(arr).save(buf, format="PNG")
        ...     return buf.getvalue()
        >>> fig, ax = plt.subplots(proj="merc")
        >>> ax.format(lonlim=(-4.0, 12.0), latlim=(46.0, 55.0), coast=True)
        >>> m = ax.add_basemap("carto_positron", zoom=4, tile_fetcher=mock_tile, use_cache=False)
        """
        from . import basemaps as _basemaps

        return _basemaps.add_basemap(
            self,
            provider,
            zoom=zoom,
            extent=extent,
            target_px=target_px,
            max_tiles=max_tiles,
            cache_dir=cache_dir,
            use_cache=use_cache,
            tile_fetcher=tile_fetcher,
            timeout=timeout,
            user_agent=user_agent,
            out_shape=out_shape,
            interpolation=interpolation,
            alpha=alpha,
            zorder=zorder,
            attribution=attribution,
            attribution_kw=attribution_kw,
        )

    def geo_stipple(
        self,
        *args: Any,
        mask: Any = None,
        pvalues: Any = None,
        alpha_level: float | None = None,
        pole_safe: bool = True,
        marker: str = "o",
        size: float = 6.0,
        color: str = "#111111",
        alpha: float | None = None,
        stride: int | tuple[int, int] = 1,
        min_spacing_deg: float | None = None,
        zorder: int | float | None = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Render pole-safe statistical significance stippling on a geographic axes.

        Applies latitude-cosine (`cos(lat)`) or equal-area spherical thinning when
        `pole_safe=True` so significance dots stay visually uniform from the
        equator to high polar latitudes without turning into solid blobs.

        Parameters
        ----------
        *args : xarray.DataArray or (lon, lat[, mask])
            A 2D CF-compliant `xarray.DataArray` (mask or p-values), or raw
            `(lon, lat, mask)` / `(lon, lat)` paired with `mask=` or `pvalues=`.
        mask : array-like of bool, optional
            Boolean significance mask (`True` = plot stipple marker).
        pvalues : array-like of float or bool, optional
            P-value array thresholded at `p < alpha_level` (default `0.05`).
        alpha_level : float, optional
            Explicit statistical significance cutoff for `pvalues`.
        pole_safe : bool, default True
            Thin longitudinal stipple density by `cos(lat)` or `min_spacing_deg`.
        marker : str, default "o"
            Scatter marker glyph (e.g. `"o"`, `"."`, `"+"`, `"x"`).
        size : float, default 6.0
            Marker area in points squared.
        color : str, default "#111111"
            Marker color.
        alpha : float, optional
            Marker opacity in `[0, 1]` (or p-value threshold when `pvalues` is
            provided without `alpha_level` and `0 < alpha <= 0.2`).
        stride : int or tuple[int, int], default 1
            Base decimation stride (`int` or `(stride_lat, stride_lon)`).
        min_spacing_deg : float, optional
            Minimum spherical separation in degrees between retained markers.
        zorder : int or float, optional
            Drawing layer order.
        label : str, optional
            Optional legend label for the significance overlay.
        **kwargs : Any
            Extra keyword arguments forwarded to `ax.scatter(...)`.

        Returns
        -------
        dict[str, Any]
            Dictionary containing `"ax"`, `"n_points"`, `"lon"`, and `"lat"`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(11)
        >>> lon = np.linspace(-180.0, 180.0, 73)
        >>> lat = np.linspace(-88.0, 88.0, 45)
        >>> LON, LAT = np.meshgrid(lon, lat)
        >>> trend = np.sin(np.deg2rad(2.0 * LON)) * np.cos(np.deg2rad(LAT))
        >>> pvals = np.clip(0.02 + 0.2 * rng.random(trend.shape), 0.0, 1.0)
        >>> fig, ax = plt.subplots(proj="robin")
        >>> ax.geo_contourf(lon, lat, trend, cmap="BuRd", coast=True)
        >>> info = ax.geo_stipple(lon, lat, pvalues=pvals, alpha=0.05, pole_safe=True)
        """
        from . import geo_recipes as _geo_recipes

        return _geo_recipes.geo_stipple(
            self,
            *args,
            mask=mask,
            pvalues=pvalues,
            alpha_level=alpha_level,
            pole_safe=pole_safe,
            marker=marker,
            size=size,
            color=color,
            alpha=alpha,
            stride=stride,
            min_spacing_deg=min_spacing_deg,
            zorder=zorder,
            label=label,
            **kwargs,
        )

    def pressure_section(
        self,
        x: Any,
        pressure_hpa: Any = None,
        data: Any = None,
        *,
        kind: str = "contourf",
        cmap: Any = None,
        levels: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        contours: Any = None,
        contour_levels: int | Sequence[float] = 8,
        contour_color: str = "#111111",
        contour_linewidth: float = 0.8,
        contour_labels: bool = False,
        u: Any = None,
        w: Any = None,
        wind_kind: str = "quiver",
        wind_stride: int | tuple[int, int] = 2,
        w_scale: float = 1.0,
        wind_color: str = "#1F2937",
        scale_height_km: float = 7.0,
        p0_hpa: float = 1013.25,
        altitude_axis: bool = True,
        altitude_label: str = "Log-pressure altitude ($z$, km)",
        p_min: float | None = None,
        p_max: float | None = None,
        auto_pa_to_hpa: bool = True,
        xlabel: str | None = None,
        ylabel: str = "Pressure ($p$, hPa)",
        title: str | None = None,
        colorbar: Any = "b",
        colorbar_kw: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Mappable:
        """Plot a vertical atmospheric log-pressure cross-section with altitude axis.

        Draws a filled cross-section on an inverted logarithmic pressure y-axis
        with an optional standard-atmosphere altitude secondary right y-axis
        (`z = -H * ln(p / p0)` in km), optional contour overlays (e.g. potential
        temperature isentropes), and optional wind quivers or barbs.

        Parameters
        ----------
        x : 1D array-like or 2D xarray.DataArray
            Horizontal coordinate (latitude/longitude/distance) or 2D CF `DataArray`.
        pressure_hpa : 1D array-like, optional
            Pressure levels in `hPa` (auto-converted from `Pa` if `max > 2000`).
        data : 2D array-like, optional
            Scalar field of shape `(n_pressure, n_x)`.
        kind : {"contourf", "pcolormesh"}, default "contourf"
            Filled field renderer.
        cmap : str or Colormap, optional
            Named colormap string or `Colormap` object applied to the filled cross-section field.
        levels : int or sequence of float, optional
            Contour levels or discrete norm boundaries.
        vmin, vmax, vcenter : float, optional
            Explicit normalization bounds and diverging center.
        norm : Norm or str, optional
            Plotato `Norm` instance, norm name string (`"linear"`, `"log"`, `"diverging"`), or spec dict.
        contours : 2D array-like, optional
            Secondary 2D field overlaid as contour lines.
        contour_levels : int or sequence of float, default 8
            Levels for overlaid `contours`.
        contour_color : str, default "#111111"
            Line color for overlaid `contours`.
        contour_linewidth : float, default 0.8
            Line width in points for overlaid `contours`.
        contour_labels : bool, default False
            Add inline numeric contour labels.
        u, w : 2D array-like, optional
            Horizontal and vertical wind components for vector overlay.
        wind_kind : {"quiver", "barbs"}, default "quiver"
            Wind vector rendering style.
        wind_stride : int or tuple[int, int], default 2
            Subsampling stride for wind vectors.
        w_scale : float, default 1.0
            Vertical wind visual scaling multiplier.
        wind_color : str, default "#1F2937"
            Wind quiver or barb color.
        scale_height_km : float, default 7.0
            Scale height `H` in km for altitude conversion.
        p0_hpa : float, default 1013.25
            Reference surface pressure `p0` in `hPa`.
        altitude_axis : bool, default True
            Attach right-hand log-pressure altitude secondary y-axis.
        altitude_label : str, default "Log-pressure altitude ($z$, km)"
            Label for the secondary altitude axis.
        p_min, p_max : float, optional
            Top and bottom pressure axis limits in `hPa`.
        auto_pa_to_hpa : bool, default True
            Convert Pascals to `hPa` automatically when `max(p) > 2000`.
        xlabel : str, optional
            Horizontal axis label.
        ylabel : str, default "Pressure ($p$, hPa)"
            Left vertical pressure axis label.
        title : str, optional
            Optional axes title.
        colorbar : bool or str, default "b"
            Colorbar placement side (`"b"`, `"r"`, `"t"`, `"l"`), `True` for default side, or `False` to omit.
        colorbar_kw : Mapping[str, Any], optional
            Extra keyword arguments passed to `colorbar(...)`.
        **kwargs : Any
            Additional keyword arguments forwarded to `contourf` or `pcolormesh`.

        Returns
        -------
        Mappable
            Color-mapped handle for the filled cross-section.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> lat = np.linspace(-80.0, 80.0, 41)
        >>> p_hpa = np.array([1000, 850, 700, 500, 300, 200, 100, 50, 20, 10], dtype=float)
        >>> LAT, P = np.meshgrid(lat, p_hpa)
        >>> jet = 36.0 * np.exp(-((np.abs(LAT) - 35.0) / 14.0) ** 2 - (np.log(P / 200.0) / 0.8) ** 2)
        >>> theta = 290.0 * (1000.0 / P) ** 0.286 - 22.0 * np.sin(np.deg2rad(LAT)) ** 2
        >>> fig, ax = plt.subplots()
        >>> m = ax.pressure_section(lat, p_hpa, jet, contours=theta, cmap="BuRd", title="Jet stream")
        """
        from . import geo_recipes as _geo_recipes

        return _geo_recipes.pressure_section(
            self,
            x,
            pressure_hpa,
            data,
            kind=kind,
            cmap=cmap,
            levels=levels,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            norm=norm,
            contours=contours,
            contour_levels=contour_levels,
            contour_color=contour_color,
            contour_linewidth=contour_linewidth,
            contour_labels=contour_labels,
            u=u,
            w=w,
            wind_kind=wind_kind,
            wind_stride=wind_stride,
            w_scale=w_scale,
            wind_color=wind_color,
            scale_height_km=scale_height_km,
            p0_hpa=p0_hpa,
            altitude_axis=altitude_axis,
            altitude_label=altitude_label,
            p_min=p_min,
            p_max=p_max,
            auto_pa_to_hpa=auto_pa_to_hpa,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            **kwargs,
        )

    def hovmoller(
        self,
        x: Any,
        time: Any = None,
        data: Any = None,
        *,
        orientation: str = "vertical",
        kind: str = "contourf",
        cmap: Any = None,
        levels: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        diverging: bool | None = None,
        norm: Any = None,
        contours: Any = None,
        contour_levels: int | Sequence[float] = 6,
        contour_color: str = "#111111",
        contour_linewidth: float = 0.75,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        colorbar: Any = "r",
        colorbar_kw: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Mappable:
        """Plot a longitude-time or latitude-time Hovmoller wave-propagation diagram.

        Supports vertical (space on x, time on y) and horizontal (time on x,
        space on y) layouts, automatic diverging colormap/norm detection for
        zero-spanning anomalies, CF/datetime/`cftime` tick labeling, and optional
        scalar contour overlays.

        Parameters
        ----------
        x : 1D array-like or 2D xarray.DataArray
            Spatial coordinate or 2D CF-compliant `xarray.DataArray`.
        time : 1D array-like, optional
            Time coordinate (`float`, `datetime64`, `datetime`, `cftime`, or ISO str).
        data : 2D array-like, optional
            Two-dimensional numeric scalar field of shape `(n_time, n_x)` (or transposed `(n_x, n_time)`).
        orientation : {"vertical", "horizontal"}, default "vertical"
            `"vertical"` places space on x and time on y; `"horizontal"` swaps them.
        kind : {"contourf", "pcolormesh"}, default "contourf"
            Primary filled rendering method.
        cmap : str or Colormap, optional
            Colormap override (auto-selects `"BuRd"` for zero-centered fields).
        levels : int or sequence of float, optional
            Contour levels or discrete norm boundaries.
        vmin, vmax, vcenter : float, optional
            Explicit normalization bounds and midpoint.
        diverging : bool, optional
            Force or disable automatic diverging normalization around zero.
        norm : Norm or str, optional
            Plotato `Norm` instance, norm name string (`"linear"`, `"log"`, `"diverging"`), or spec dict.
        contours : 2D array-like, optional
            Optional secondary 2D scalar field overlaid as isolines.
        contour_levels : int or sequence of float, default 6
            Contour levels for `contours`.
        contour_color : str, default "#111111"
            Stroke color for overlaid `contours`.
        contour_linewidth : float, default 0.75
            Line width in points for overlaid `contours`.
        xlabel, ylabel : str, optional
            Explicit axis labels.
        title : str, optional
            Optional axes title.
        colorbar : bool or str, default "r"
            Colorbar placement side (`"r"`, `"b"`, `"t"`, `"l"`), `True` for default side, or `False` to omit.
        colorbar_kw : Mapping[str, Any], optional
            Extra keyword arguments forwarded to `colorbar(...)`.
        **kwargs : Any
            Additional keyword arguments forwarded to `contourf` or `pcolormesh`.

        Returns
        -------
        Mappable
            Color-mapped handle for the Hovmoller diagram.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> lon = np.linspace(0.0, 360.0, 73)
        >>> days = np.arange("2025-01-01", "2025-03-02", dtype="datetime64[D]")
        >>> LON, T = np.meshgrid(lon, np.arange(days.size, dtype=float))
        >>> olr = 25.0 * np.sin(np.deg2rad(2.0 * LON) - 2.0 * np.pi * T / 30.0)
        >>> fig, ax = plt.subplots()
        >>> m = ax.hovmoller(lon, days, olr, orientation="vertical", title="Tropical wave")
        """
        from . import geo_recipes as _geo_recipes

        return _geo_recipes.hovmoller(
            self,
            x,
            time,
            data,
            orientation=orientation,
            kind=kind,
            cmap=cmap,
            levels=levels,
            vmin=vmin,
            vmax=vmax,
            vcenter=vcenter,
            diverging=diverging,
            norm=norm,
            contours=contours,
            contour_levels=contour_levels,
            contour_color=contour_color,
            contour_linewidth=contour_linewidth,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            **kwargs,
        )

    def weather_front(
        self,
        lon: Any,
        lat: Any,
        *,
        kind: str = "cold",
        side: int = 1,
        spacing: float | None = None,
        symbol_size: float | None = None,
        color: str | None = None,
        linewidth: float = 1.8,
        alpha: float = 1.0,
        smooth: bool = True,
        label: str | None = None,
        zorder: int | float | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Draw a synoptic meteorological front curve with WMO front symbols.

        Renders cold (blue triangles), warm (red semicircles), occluded (alternating
        purple triangles and semicircles), or stationary (opposing blue triangles
        and red semicircles) fronts smoothly in data or geographic coordinates.

        Parameters
        ----------
        lon : 1D array-like
            X or longitude coordinates along the frontal curve (`>= 2` points).
        lat : 1D array-like
            Y or latitude coordinates along the frontal curve.
        kind : {"cold", "warm", "occluded", "stationary"}, default "cold"
            Synoptic front type.
        side : {1, -1}, default 1
            Advancing side normal orientation (`+1` = left, `-1` = right).
        spacing : float, optional
            Arc-length spacing between consecutive symbols in coordinate units.
        symbol_size : float, optional
            Triangle base width / semicircle diameter in coordinate units.
        color : str, optional
            Optional color override for the curve and symbols.
        linewidth : float, default 1.8
            Frontal curve width in points.
        alpha : float, default 1.0
            Opacity in `[0, 1]`.
        smooth : bool, default True
            Apply Catmull-Rom smoothing for curves with 3 or more control points.
        label : str, optional
            Optional legend label.
        zorder : int or float, optional
            Drawing layer order.
        **kwargs : Any
            Additional keyword arguments forwarded to `ax.plot(...)`.

        Returns
        -------
        Axes
            This axes for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> lon_c = np.array([-20.0, -14.0, -8.0, -2.0, 4.0])
        >>> lat_c = np.array([42.0, 46.0, 50.0, 52.5, 55.0])
        >>> lon_w = np.array([4.0, 10.0, 16.0, 22.0])
        >>> lat_w = np.array([55.0, 53.5, 51.0, 48.0])
        >>> fig, ax = plt.subplots(proj="merc")
        >>> ax.format(lonlim=(-28, 28), latlim=(36, 64), coast=True)
        >>> ax.weather_front(lon_c, lat_c, kind="cold", side=-1, label="Cold front")
        >>> ax.weather_front(lon_w, lat_w, kind="warm", side=1, label="Warm front")
        """
        from . import geo_recipes as _geo_recipes

        return _geo_recipes.weather_front(
            self,
            lon,
            lat,
            kind=kind,
            side=side,
            spacing=spacing,
            symbol_size=symbol_size,
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            smooth=smooth,
            label=label,
            zorder=zorder,
            **kwargs,
        )

    def beachball(
        self,
        focal_mechanism: Sequence[float] | np.ndarray,
        *,
        xy: tuple[float, float] = (0.0, 0.0),
        radius: float = 1.0,
        width_pt: float | None = None,
        projection: str = "schmidt",
        facecolor: str = "#1F2937",
        bgcolor: str = "#FFFFFF",
        edgecolor: str = "#111111",
        linewidth: float = 1.0,
        alpha: float = 1.0,
        resolution: int = 72,
        aspect_corr: float | None = None,
        zorder: int | float | None = None,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Render a lower-hemisphere seismic focal-mechanism beachball on this axes.

        Supports both 3-tuple `(strike_deg, dip_deg, rake_deg)` double-couple
        focal mechanisms and full 6-component Harvard/GCMT symmetric moment
        tensors `[Mrr, Mtt, Mpp, Mrt, Mrp, Mtp]` on 2D `Axes` and `GeoAxes`.

        Parameters
        ----------
        focal_mechanism : sequence of 3 or 6 floats, or (3, 3) ndarray
            Double-couple `(strike_deg, dip_deg, rake_deg)`, 6-component moment
            tensor `[Mrr, Mtt, Mpp, Mrt, Mrp, Mtp]`, or `3x3` symmetric matrix.
        xy : tuple[float, float], default (0.0, 0.0)
            Center `(x, y)` or `(lon, lat)` coordinates.
        radius : float, default 1.0
            Beachball radius in vertical data units (degrees latitude on `GeoAxes`).
        width_pt : float, optional
            Optional target diameter in typographic points.
        projection : {"schmidt", "wulff"}, default "schmidt"
            Lower-hemisphere projection (`"schmidt"` equal-area or `"wulff"` stereographic).
        facecolor : str, default "#1F2937"
            Compressional (`P > 0`) quadrant fill color.
        bgcolor : str, default "#FFFFFF"
            Dilatational (`P < 0`) quadrant fill color.
        edgecolor : str, default "#111111"
            Outer beachball rim stroke color.
        linewidth : float, default 1.0
            Outer rim stroke width in points.
        alpha : float, default 1.0
            Opacity in `[0, 1]`.
        resolution : int, default 72
            Sampling grid resolution for vector nodal-surface extraction.
        aspect_corr : float, optional
            Explicit horizontal-to-vertical radius ratio `rx / ry`.
        zorder : int or float, optional
            Drawing layer order.
        label : str, optional
            Optional legend label.

        Returns
        -------
        dict[str, Any]
            Dictionary containing `"ax"`, `"moment_tensor"`, `"xy"`, `"radius"`,
            `"n_patches"`, and `"compressional_fraction"`.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots()
        >>> r1 = ax.beachball((0.0, 90.0, 0.0), xy=(0.0, 0.0), radius=0.9, facecolor="#1D4ED8")
        >>> r2 = ax.beachball((0.0, 45.0, 90.0), xy=(2.4, 0.0), radius=0.9, facecolor="#DC2626")
        >>> r3 = ax.beachball([0.8, -0.5, -0.3, 0.2, -0.1, 0.4], xy=(4.8, 0.0), radius=0.9)
        >>> ax.format(xlim=(-1.4, 6.2), ylim=(-1.4, 1.4), aspect=1.0, xlabel="Easting ($x$, km)", ylabel="Northing ($y$, km)")
        """
        from . import geo_seismo_strat as _geo_seismo_strat

        return _geo_seismo_strat.beachball(
            self,
            focal_mechanism,
            xy=xy,
            radius=radius,
            width_pt=width_pt,
            projection=projection,
            facecolor=facecolor,
            bgcolor=bgcolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
            resolution=resolution,
            aspect_corr=aspect_corr,
            zorder=zorder,
            label=label,
        )

    def beachballs(
        self,
        focal_mechanisms: Sequence[Sequence[float] | np.ndarray],
        xs: Sequence[float] | np.ndarray,
        ys: Sequence[float] | np.ndarray,
        *,
        radii: float | Sequence[float] = 1.0,
        facecolors: str | Sequence[str] = "#1F2937",
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Render a catalog of seismic focal-mechanism beachballs at `(xs, ys)`.

        Parameters
        ----------
        focal_mechanisms : sequence of focal mechanisms
            Sequence of `N` 3-tuples `(strike, dip, rake)` or 6-element moment tensors.
        xs, ys : 1D array-like
            Horizontal/longitude and vertical/latitude coordinates of length `N`.
        radii : float or sequence of float, default 1.0
            Uniform or per-event beachball radii.
        facecolors : str or sequence of str, default "#1F2937"
            Uniform or per-event compressional quadrant colors.
        **kwargs : Any
            Additional keyword arguments forwarded to each `beachball(...)` call.

        Returns
        -------
        list[dict[str, Any]]
            List of result dictionaries from each `beachball(...)` call.

        Examples
        --------
        >>> import plotato as plt
        >>> fms = [(10.0, 85.0, 5.0), (140.0, 40.0, 90.0), (210.0, 55.0, -80.0)]
        >>> lons, lats = [138.0, 141.5, 143.0], [35.5, 37.8, 39.2]
        >>> fig, ax = plt.subplots(proj="merc")
        >>> ax.format(lonlim=(132, 148), latlim=(32, 43), coast=True)
        >>> res = ax.beachballs(fms, lons, lats, radii=[0.7, 1.0, 0.85], facecolors=["#1D4ED8", "#DC2626", "#059669"])
        """
        from . import geo_seismo_strat as _geo_seismo_strat

        return _geo_seismo_strat.beachballs(
            self,
            focal_mechanisms,
            xs,
            ys,
            radii=radii,
            facecolors=facecolors,
            **kwargs,
        )

    def stratigraphic_column(
        self,
        beds: Sequence[Mapping[str, Any]] | Any,
        *,
        depth_mode: str = "depth",
        x0: float = 0.0,
        width: float = 1.0,
        show_labels: bool = True,
        label_offset: float = 0.14,
        label_fontsize: float = 8.0,
        show_grain_axis: bool = True,
        edgecolor: str = "#1F2937",
        linewidth: float = 0.85,
        alpha: float = 1.0,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        zorder: int | float | None = None,
    ) -> Axes:
        """Plot a publication geological stratigraphic lithology column on this axes.

        Renders stacked lithology beds with 12 built-in vector geological patterns
        (`"sandstone"`, `"shale"`, `"limestone"`, `"dolomite"`, `"conglomerate"`,
        `"siltstone"`, `"basalt"`, `"granite"`, `"coal"`, `"evaporite"`, `"chert"`,
        `"tuff"`), variable Wentworth grain-size widths, inverted depth or upward
        height axis, and right-hand formation labels.

        Parameters
        ----------
        beds : sequence of Mapping or DataFrame
            Ordered beds, each providing either `"thickness"` or (`"top"`, `"bottom"`),
            plus `"lithology"`, optional `"grain_size"`, `"label"`/`"formation"`,
            and optional `"color"`.
        depth_mode : {"depth", "height"}, default "depth"
            `"depth"` inverts the y-axis (`0` at top); `"height"` increases upward.
        x0 : float, default 0.0
            Left x-coordinate of the column.
        width : float, default 1.0
            Reference column width for `grain_size = 1.0`.
        show_labels : bool, default True
            Draw formation/bed annotations along the right side.
        label_offset : float, default 0.14
            Horizontal spacing between widest bed edge and labels.
        label_fontsize : float, default 8.0
            Font size in points for formation labels.
        show_grain_axis : bool, default True
            Label x-axis with Wentworth grain-size ticks (`Clay`, `Silt`, `Sand`, `Gravel`).
        edgecolor : str, default "#1F2937"
            Bed boundary outline color.
        linewidth : float, default 0.85
            Bed boundary outline width in points.
        alpha : float, default 1.0
            Opacity in `[0, 1]`.
        xlabel, ylabel : str, optional
            Explicit horizontal and vertical axis labels.
        title : str, optional
            Optional axes title.
        zorder : int or float, optional
            Drawing layer order.

        Returns
        -------
        Axes
            This axes for method chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> beds = [
        ...     {"thickness": 4.0, "lithology": "shale", "grain_size": "clay", "formation": "Caprock Shale"},
        ...     {"thickness": 6.5, "lithology": "sandstone", "grain_size": "medium", "formation": "Navajo Sst"},
        ...     {"thickness": 5.0, "lithology": "limestone", "grain_size": "carbonate", "formation": "Kaibab Lst"},
        ...     {"thickness": 3.5, "lithology": "conglomerate", "grain_size": "gravel", "formation": "Basal Cgl"},
        ... ]
        >>> fig, ax = plt.subplots()
        >>> ax.stratigraphic_column(beds, depth_mode="depth", title="Basin Core Log")
        """
        from . import geo_seismo_strat as _geo_seismo_strat

        return _geo_seismo_strat.stratigraphic_column(
            self,
            beds,
            depth_mode=depth_mode,
            x0=x0,
            width=width,
            show_labels=show_labels,
            label_offset=label_offset,
            label_fontsize=label_fontsize,
            show_grain_axis=show_grain_axis,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            zorder=zorder,
        )

    def great_circle(
        self,
        lon0: float,
        lat0: float,
        lon1: float,
        lat1: float,
        *,
        color: Any = None,
        lw: float = 1.8,
        linewidth: float | None = None,
        ls: str = "-",
        linestyle: str | None = None,
        alpha: float = 0.9,
        n_points: int = 96,
        n_arrows: int = 1,
        arrow_size: float = 6.5,
        endpoint_markers: bool = True,
        marker_size: float = 28.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> float:
        """Draw a geodesic great-circle route with antimeridian splitting and directional arrows.

        Parameters
        ----------
        lon0, lat0 : float
            Origin longitude and latitude in degrees.
        lon1, lat1 : float
            Destination longitude and latitude in degrees.
        color : str or RGB(A), optional
            Route line and marker color (defaults to the next axes cycle color).
        lw, linewidth : float, default 1.8
            Route stroke width in points (``linewidth`` overrides ``lw``).
        ls, linestyle : str, default "-"
            Line style (``"-"``, ``"--"``, ``":"``, ``"-."``).
        alpha : float, default 0.9
            Stroke opacity in ``[0, 1]``.
        n_points : int, default 96
            Number of spherical interpolation samples along the geodesic.
        n_arrows : int, default 1
            Number of evenly spaced directional arrowheads along the route.
        arrow_size : float, default 6.5
            Arrowhead size in points.
        endpoint_markers : bool, default True
            Draw circular markers at the origin and destination.
        marker_size : float, default 28.0
            Endpoint marker area in ``pt**2``.
        label : str, optional
            Legend label for the route.
        zorder : int, optional
            Layering priority.

        Returns
        -------
        float
            Great-circle distance between origin and destination in kilometers.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(proj="eqearth", refwidth=4.6)
        >>> ax.basemap("minimal")
        >>> dist_km = ax.great_circle(139.69, 35.69, -122.42, 37.77, color="#38bdf8", n_arrows=2)
        >>> ax.format(title="Tokyo to San Francisco Geodesic")
        >>> assert dist_km > 8000.0 and "<svg" in fig.to_svg()
        """
        eff_lw = float(linewidth if linewidth is not None else lw)
        eff_ls = str(linestyle if linestyle is not None else ls)
        eff_color = _coerce_single_color(color)
        return float(
            self._handle.add_great_circle(
                self._id,
                float(lon0),
                float(lat0),
                float(lon1),
                float(lat1),
                color=str(eff_color) if eff_color is not None else None,
                linewidth=eff_lw,
                linestyle=eff_ls,
                alpha=float(alpha),
                n_points=int(n_points),
                n_arrows=int(n_arrows),
                arrow_size=float(arrow_size),
                endpoint_markers=bool(endpoint_markers),
                marker_size=float(marker_size),
                label=str(label) if label is not None else None,
                zorder=int(zorder) if zorder is not None else None,
            )
        )

    def tissot(
        self,
        lons: Any,
        lats: Any,
        *,
        radius_km: float = 500.0,
        color: Any = None,
        edgecolor: Any = None,
        edgewidth: float = 0.8,
        alpha: float = 0.35,
        n_points: int = 64,
        zorder: int | None = None,
    ) -> int:
        """Draw Tissot's indicatrix geodesic circles to visualize projection distortion.

        Parameters
        ----------
        lons, lats : array-like of float
            Paired center longitudes and latitudes in degrees (1D sequences or matching
            2D meshgrid arrays).
        radius_km : float, default 500.0
            True geodesic radius of each spherical circle in kilometers.
        color : str or RGB(A), optional
            Fill color for the indicatrices (defaults to the next axes cycle color).
        edgecolor : str or RGB(A), optional
            Outline stroke color (defaults to ``color``).
        edgewidth : float, default 0.8
            Outline stroke width in points.
        alpha : float, default 0.35
            Fill opacity in ``[0, 1]``.
        n_points : int, default 64
            Number of vertices sampled per circle.
        zorder : int, optional
            Layering priority.

        Returns
        -------
        int
            Number of projected polygon patches emitted.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> lon, lat = np.meshgrid(np.arange(-150.0, 180.0, 60.0), np.arange(-60.0, 90.0, 30.0))
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.6)
        >>> ax.basemap("minimal")
        >>> n_patches = ax.tissot(lon, lat, radius_km=450.0, color="#ef4444", alpha=0.35)
        >>> assert n_patches > 0 and "<svg" in fig.to_svg()
        """
        lon_list = [
            float(v) for v in np.atleast_1d(np.asarray(lons, dtype=np.float64)).ravel()
        ]
        lat_list = [
            float(v) for v in np.atleast_1d(np.asarray(lats, dtype=np.float64)).ravel()
        ]
        eff_color = _coerce_single_color(color)
        eff_edgecolor = _coerce_single_color(edgecolor)
        return int(
            self._handle.add_tissot(
                self._id,
                lon_list,
                lat_list,
                float(radius_km),
                color=str(eff_color) if eff_color is not None else None,
                edgecolor=str(eff_edgecolor) if eff_edgecolor is not None else None,
                edgewidth=float(edgewidth),
                alpha=float(alpha),
                n_points=int(n_points),
                zorder=int(zorder) if zorder is not None else None,
            )
        )

    def north_arrow(
        self,
        *,
        x: float = 0.92,
        y: float = 0.86,
        size: float = 0.10,
        label: str = "N",
        color: Any = None,
        accent_color: Any = None,
    ) -> Axes:
        """Add a two-tone cartographic compass north arrow in axes-fraction coordinates.

        Parameters
        ----------
        x, y : float, default 0.92, 0.86
            Center position in axes-fraction coordinates ``[0, 1]``.
        size : float, default 0.10
            Arrow height as a fraction of the axes height.
        label : str, default "N"
            Label placed above the compass tip (pass ``""`` to hide).
        color : str or RGB(A), optional
            Primary dark/foreground facet color (auto-contrasted if omitted).
        accent_color : str or RGB(A), optional
            Secondary light/accent facet color (auto-contrasted if omitted).

        Returns
        -------
        Axes
            This axes for method chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.6)
        >>> ax.basemap("physical").north_arrow(x=0.92, y=0.86, size=0.10)
        >>> ax.format(title="Physical Map with North Arrow")
        >>> svg = fig.to_svg()
        >>> assert "<svg" in svg
        """
        eff_color = _coerce_single_color(color)
        eff_accent = _coerce_single_color(accent_color)
        self._handle.add_north_arrow(
            self._id,
            x_frac=float(x),
            y_frac=float(y),
            size_frac=float(size),
            label=str(label),
            color=str(eff_color) if eff_color is not None else None,
            accent_color=str(eff_accent) if eff_accent is not None else None,
        )
        return self

    def geo_scalebar(
        self,
        *,
        x: float = 0.08,
        y: float = 0.08,
        length: float | None = None,
        units: ScalebarUnits | str = "km",
        color: Any = None,
        bg_color: Any = None,
        segments: int = 4,
    ) -> float:
        """Add an alternating-segment geodesic scale bar calibrated at the map center.

        Parameters
        ----------
        x, y : float, default 0.08, 0.08
            Lower-left anchor in axes-fraction coordinates ``[0, 1]``.
        length : float, optional
            Explicit scale bar length in ``units``; when omitted, a clean rounded
            length is chosen automatically from the map's geodesic span.
        units : {"km", "mi"} or str, default "km"
            Distance units for the scale bar ticks and label.
        color : str or RGB(A), optional
            Primary bar and tick color (auto-contrasted if omitted).
        bg_color : str or RGB(A), optional
            Alternating segment fill color (auto-contrasted if omitted).
        segments : int, default 4
            Number of alternating light/dark segments.

        Returns
        -------
        float
            Rendered geodesic length of the scale bar in ``units``.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.6)
        >>> ax.basemap("physical")
        >>> km = ax.geo_scalebar(units="km", segments=4)
        >>> ax.format(title="Geodesic Scale Bar")
        >>> assert km > 0.0 and "<svg" in fig.to_svg()
        """
        eff_color = _coerce_single_color(color)
        eff_bg = _coerce_single_color(bg_color)
        return float(
            self._handle.add_geo_scalebar(
                self._id,
                x_frac=float(x),
                y_frac=float(y),
                length=float(length) if length is not None else None,
                units=str(units),
                color=str(eff_color) if eff_color is not None else None,
                bg_color=str(eff_bg) if eff_bg is not None else None,
                segments=int(segments),
            )
        )

    @property
    def coords(self) -> WcsCoordsProxy:
        """Return the drop-in Astropy `WCSAxes.coords` proxy for this axes."""
        if self._coords_proxy is None:
            self._coords_proxy = WcsCoordsProxy(self)
        return self._coords_proxy

    def get_transform(self, frame: str = "world") -> WcsTransform:
        """Return a `WcsTransform` token for `frame` (`'world'`, `'galactic'`, `'icrs'`, `'fk5'`, `'ecliptic'`).

        Parameters
        ----------
        frame : {'world', 'galactic', 'icrs', 'fk5', 'ecliptic'} or str, default 'world'
            Target celestial coordinate frame identifier used when plotting
            coordinates with ``transform=ax.get_transform(frame)``.

        Returns
        -------
        WcsTransform
            Coordinate transform handle bound to this WCS axes and frame.
        """
        return WcsTransform(self, frame=frame)

    def get_coords_overlay(
        self,
        frame: str,
        *,
        show_grid: bool = True,
        grid_color: str | None = None,
        grid_alpha: float = 0.65,
        grid_linestyle: str = ":",
        grid_linewidth: float = 0.6,
        spacing_lon_deg: float | None = None,
        spacing_lat_deg: float | None = None,
        formatter_lon: str | None = None,
        formatter_lat: str | None = None,
        show_top_ticks: bool = True,
        show_right_ticks: bool = True,
        label_lon: str | None = None,
        label_lat: str | None = None,
    ) -> WcsOverlayProxy:
        """Add and return a `WcsOverlayProxy` for a secondary sky coordinate frame.

        Parameters
        ----------
        frame : {'galactic', 'icrs', 'fk5', 'ecliptic'} or str
            Secondary celestial coordinate frame overlaid on top of the primary
            WCS projection.
        show_grid : bool, default True
            Draw curved coordinate gridlines for the overlaid sky frame.
        grid_color : str or None, optional
            Optional CSS/hex color for the overlay gridlines.
        grid_alpha : float, default 0.65
            Opacity in ``[0.0, 1.0]`` for the overlay gridlines.
        grid_linestyle : str, default ":"
            Line style for the overlay gridlines (e.g. ``":"``, ``"--"``).
        grid_linewidth : float, default 0.6
            Gridline stroke width in points.
        spacing_lon_deg : float or None, optional
            Explicit longitude gridline spacing in degrees.
        spacing_lat_deg : float or None, optional
            Explicit latitude gridline spacing in degrees.
        formatter_lon : str or None, optional
            Optional sexagesimal or decimal format string for longitude ticks.
        formatter_lat : str or None, optional
            Optional sexagesimal or decimal format string for latitude ticks.
        show_top_ticks : bool, default True
            Display overlay ticks and labels along the top spine.
        show_right_ticks : bool, default True
            Display overlay ticks and labels along the right spine.
        label_lon : str or None, optional
            Optional axis label for the overlay longitude coordinate.
        label_lat : str or None, optional
            Optional axis label for the overlay latitude coordinate.

        Returns
        -------
        WcsOverlayProxy
            Proxy handle for further styling of the secondary coordinate overlay.
        """
        overlay_idx = self._handle.add_wcs_overlay(
            self._id,
            str(frame),
            show_grid=bool(show_grid),
            grid_color=grid_color,
            grid_alpha=float(grid_alpha),
            grid_linestyle=str(grid_linestyle),
            grid_linewidth=float(grid_linewidth),
            spacing_lon_deg=spacing_lon_deg,
            spacing_lat_deg=spacing_lat_deg,
            formatter_lon=formatter_lon,
            formatter_lat=formatter_lat,
            show_top_ticks=bool(show_top_ticks),
            show_right_ticks=bool(show_right_ticks),
            label_lon=label_lon,
            label_lat=label_lat,
        )
        return WcsOverlayProxy(self, overlay_idx, str(frame))

    def add_beam(
        self,
        major: Any,
        minor: Any,
        pa: float = 0.0,
        corner: str = "bottom left",
        *,
        facecolor: str | None = None,
        edgecolor: str | None = None,
        frame: bool = True,
        pad: float = 0.05,
    ) -> Axes:
        """Draw a synthesized radio/sub-mm beam ellipse (`major`, `minor` in deg or `astropy.units.Quantity`).

        Parameters
        ----------
        major : float or astropy.units.Quantity
            Full width at half maximum (FWHM) of the beam major axis in degrees
            or as an angular ``astropy.units.Quantity`` (for example arcseconds).
        minor : float or astropy.units.Quantity
            Full width at half maximum (FWHM) of the beam minor axis in degrees
            or as an angular ``astropy.units.Quantity``.
        pa : float, default 0.0
            Beam position angle in degrees measured east of north.
        corner : str, default "bottom left"
            Inset corner anchor (``"bottom left"``, ``"bottom right"``,
            ``"top left"``, or ``"top right"``).
        facecolor : str or None, optional
            Fill color of the beam ellipse.
        edgecolor : str or None, optional
            Outline stroke color of the beam ellipse.
        frame : bool, default True
            Draw a framed inset background box behind the beam ellipse.
        pad : float, default 0.05
            Fractional axes padding separating the beam box from the corner.

        Returns
        -------
        Axes
            This WCS axes handle for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> from astropy.wcs import WCS
        >>> import plotato as plt
        >>> wcs = WCS(naxis=2)
        >>> wcs.wcs.crpix = [32.0, 32.0]
        >>> wcs.wcs.cdelt = [-0.01, 0.01]
        >>> wcs.wcs.crval = [202.47, 47.20]
        >>> wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        >>> yy, xx = np.mgrid[:64, :64]
        >>> sky = np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / 128.0)
        >>> fig, ax = plt.subplots(projection=wcs, refwidth=3.6)
        >>> ax.imshow(sky, origin="lower", cmap="Magma")
        >>> ax.add_beam(major=0.12, minor=0.08, pa=30.0)
        >>> assert "<svg" in fig.to_svg()
        """
        self._handle.set_wcs_beam(
            self._id,
            float(_to_deg(major)),  # type: ignore[arg-type]
            float(_to_deg(minor)),  # type: ignore[arg-type]
            pa_deg=float(pa),
            corner=str(corner),
            facecolor=facecolor,
            edgecolor=edgecolor,
            frame=bool(frame),
            pad_frac=float(pad),
        )
        return self

    def add_scalebar(
        self,
        length: Any,
        label: str | None = None,
        corner: str = "bottom right",
        *,
        color: str | None = None,
        linewidth: float = 1.8,
        frame: bool = True,
        pad: float = 0.05,
    ) -> Axes:
        """Draw an angular scalebar (`length` in deg or `astropy.units.Quantity`).

        Parameters
        ----------
        length : float or astropy.units.Quantity
            Angular span of the scalebar in degrees or as an angular
            ``astropy.units.Quantity`` (such as arcminutes or arcseconds).
        label : str or None, optional
            Text annotation printed above the scalebar (auto-formatted when
            ``None``).
        corner : str, default "bottom right"
            Inset corner anchor (``"bottom right"``, ``"bottom left"``,
            ``"top right"``, or ``"top left"``).
        color : str or None, optional
            Stroke and label color for the scalebar.
        linewidth : float, default 1.8
            Bar stroke width in points.
        frame : bool, default True
            Draw a framed background card behind the scalebar.
        pad : float, default 0.05
            Fractional axes padding separating the scalebar from the corner.

        Returns
        -------
        Axes
            This WCS axes handle for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> from astropy.wcs import WCS
        >>> import plotato as plt
        >>> wcs = WCS(naxis=2)
        >>> wcs.wcs.crpix = [32.0, 32.0]
        >>> wcs.wcs.cdelt = [-0.01, 0.01]
        >>> wcs.wcs.crval = [202.47, 47.20]
        >>> wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        >>> yy, xx = np.mgrid[:64, :64]
        >>> sky = np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / 128.0)
        >>> fig, ax = plt.subplots(projection=wcs, refwidth=3.6)
        >>> ax.imshow(sky, origin="lower", cmap="Magma")
        >>> ax.add_scalebar(length=0.20, label="12'")
        >>> assert "<svg" in fig.to_svg()
        """
        self._handle.set_wcs_scalebar(
            self._id,
            float(_to_deg(length)),  # type: ignore[arg-type]
            label=str(label) if label is not None else None,
            corner=str(corner),
            color=color,
            linewidth=float(linewidth),
            frame=bool(frame),
            pad_frac=float(pad),
        )
        return self

    def pixel_to_world(self, px: float, py: float) -> tuple[float, float] | None:
        """Convert 0-indexed pixel `(px, py)` to sky `(ra_deg, dec_deg)` on a native WCS axes.

        Parameters
        ----------
        px : float
            Zero-indexed horizontal image pixel coordinate.
        py : float
            Zero-indexed vertical image pixel coordinate.

        Returns
        -------
        tuple of (float, float) or None
            Sky coordinates ``(ra_deg, dec_deg)`` in degrees, or ``None`` if
            the axes has no active WCS projection or the point is off-sky.

        Examples
        --------
        >>> from astropy.wcs import WCS
        >>> import plotato as plt
        >>> wcs = WCS(naxis=2)
        >>> wcs.wcs.crpix = [32.0, 32.0]
        >>> wcs.wcs.cdelt = [-0.01, 0.01]
        >>> wcs.wcs.crval = [202.47, 47.20]
        >>> wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        >>> fig, ax = plt.subplots(projection=wcs, refwidth=3.4)
        >>> ra, dec = ax.pixel_to_world(31.0, 31.0)
        >>> assert abs(ra - 202.47) < 0.05 and abs(dec - 47.20) < 0.05
        """
        return self._handle.wcs_pixel_to_world(self._id, float(px), float(py))

    def world_to_pixel(
        self, ra_deg: float, dec_deg: float
    ) -> tuple[float, float] | None:
        """Convert sky `(ra_deg, dec_deg)` to 0-indexed pixel `(px, py)` on a native WCS axes.

        Parameters
        ----------
        ra_deg : float
            Right ascension (or primary sky longitude) in degrees.
        dec_deg : float
            Declination (or primary sky latitude) in degrees.

        Returns
        -------
        tuple of (float, float) or None
            Zero-indexed image pixel coordinates ``(px, py)``, or ``None`` if
            the axes has no active WCS projection or the coordinate fails to project.

        Examples
        --------
        >>> from astropy.wcs import WCS
        >>> import plotato as plt
        >>> wcs = WCS(naxis=2)
        >>> wcs.wcs.crpix = [32.0, 32.0]
        >>> wcs.wcs.cdelt = [-0.01, 0.01]
        >>> wcs.wcs.crval = [202.47, 47.20]
        >>> wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        >>> fig, ax = plt.subplots(projection=wcs, refwidth=3.4)
        >>> px, py = ax.world_to_pixel(202.47, 47.20)
        >>> assert abs(px - 31.0) < 0.5 and abs(py - 31.0) < 0.5
        """
        return self._handle.wcs_world_to_pixel(self._id, float(ra_deg), float(dec_deg))

    def stereonet(self, kind: str = "schmidt", **kwargs: Any) -> Axes:
        """Configure this axes as a lower-hemisphere Wulff or Schmidt stereonet.

        Parameters
        ----------
        kind : {'schmidt', 'wulff'}, default 'schmidt'
            Hemispheric projection type: equal-area ``'schmidt'`` or conformal
            equal-angle ``'wulff'``.
        **kwargs : Any
            Additional grid styling keyword arguments forwarded to
            :func:`plotato.sci_proj.stereonet_grid`.

        Returns
        -------
        Axes
            This axes configured as a lower-hemisphere stereonet.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.4)
        >>> ax.stereonet(kind="schmidt", grid_spacing_deg=15.0)
        >>> ax.stereonet_planes([35.0, 140.0], [50.0, 32.0], color="#2563eb")
        >>> ax.format(title="Lower-Hemisphere Schmidt Stereonet")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import stereonet as _stereonet

        return _stereonet.stereonet_grid(self, kind=kind, **kwargs)

    def stereonet_planes(self, strikes: Any, dips: Any = None, **kwargs: Any) -> Any:
        """Plot planar features as lower-hemisphere stereonet great-circle traces.

        Parameters
        ----------
        strikes : float or array-like of float
            Right-hand-rule strike azimuth(s) in degrees clockwise from north,
            or an ``(N, 2)`` sequence of ``(strike, dip)`` pairs when ``dips``
            is omitted.
        dips : float, array-like of float, or None, optional
            Plane dip angle(s) in degrees measured downward from horizontal
            (``0`` to ``90``), matching ``strikes`` in length.
        **kwargs : Any
            Styling options forwarded to :func:`plotato.sci_proj.stereonet_planes`.

        Returns
        -------
        Axes
            This stereonet axes handle for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.4)
        >>> ax.stereonet(kind="schmidt")
        >>> ax.stereonet_planes([25.0, 115.0, 240.0], [40.0, 65.0, 55.0], color="#0284c7", linewidth=1.6)
        >>> ax.format(title="Fault Plane Traces")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import stereonet as _stereonet

        return _stereonet.stereonet_planes(self, strikes, dips, **kwargs)

    def stereonet_poles(
        self,
        trends_or_strikes: Any,
        plunges_or_dips: Any = None,
        from_planes: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Plot lower-hemisphere lineations or plane normal poles on a stereonet.

        Parameters
        ----------
        trends_or_strikes : float or array-like of float
            Lineation trend azimuth(s) in degrees (or plane strike azimuth(s)
            when ``from_planes=True``), or an ``(N, 2)`` pair sequence.
        plunges_or_dips : float, array-like of float, or None, optional
            Lineation plunge angle(s) in degrees (or plane dip angle(s) when
            ``from_planes=True``), matching ``trends_or_strikes``.
        from_planes : bool, default False
            When ``True``, interpret inputs as ``(strike, dip)`` planes and
            plot their lower-hemisphere normal poles.
        **kwargs : Any
            Marker and Kamb contour options forwarded to
            :func:`plotato.sci_proj.stereonet_poles`.

        Returns
        -------
        Axes or Mappable
            This stereonet axes (or ``Mappable`` when contouring/color-mapping).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(7)
        >>> strikes = rng.normal(125.0, 12.0, size=24) % 360.0
        >>> dips = np.clip(rng.normal(48.0, 8.0, size=24), 5.0, 85.0)
        >>> fig, ax = plt.subplots(refwidth=3.4)
        >>> ax.stereonet("schmidt")
        >>> ax.stereonet_poles(strikes, dips, from_planes=True, color="#dc2626")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import stereonet as _stereonet

        return _stereonet.stereonet_poles(
            self,
            trends_or_strikes,
            plunges_or_dips,
            from_planes=from_planes,
            **kwargs,
        )

    def stereonet_small_circle(
        self, trend: float, plunge: float, half_angle: float, **kwargs: Any
    ) -> Any:
        """Plot a conical small circle around ``(trend, plunge)`` on a stereonet.

        Parameters
        ----------
        trend : float
            Cone axis azimuth trend in degrees clockwise from north.
        plunge : float
            Cone axis plunge angle in degrees below horizontal.
        half_angle : float
            Angular half-aperture radius of the cone in degrees.
        **kwargs : Any
            Line styling keyword arguments forwarded to
            :func:`plotato.sci_proj.stereonet_small_circle`.

        Returns
        -------
        Axes
            This stereonet axes handle for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.4)
        >>> ax.stereonet("wulff")
        >>> ax.stereonet_small_circle(trend=60.0, plunge=35.0, half_angle=25.0, color="#7c3aed", linewidth=1.6)
        >>> ax.format(title=r"Conical Small Circle ($\\alpha = 25^\\circ$)")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import stereonet as _stereonet

        return _stereonet.stereonet_small_circle(
            self, trend, plunge, half_angle, **kwargs
        )

    def ipf_triangle(self, orientations: Any = None, **kwargs: Any) -> Any:
        """Configure a cubic ``[001]-[101]-[111]`` inverse pole figure (IPF) triangle.

        Parameters
        ----------
        orientations : array-like of float or None, optional
            Optional crystallographic direction vectors of shape ``(N, 3)`` or
            Euler angles folded into the cubic fundamental triangle; pass
            ``None`` to render the reference IPF frame alone.
        **kwargs : Any
            Rendering and coloring options forwarded to
            :func:`plotato.sci_proj.ipf_triangle`.

        Returns
        -------
        Axes
            This axes configured as a cubic IPF triangle.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(13)
        >>> dirs = rng.normal(size=(40, 3))
        >>> fig, ax = plt.subplots(refwidth=3.2)
        >>> ax.ipf_triangle(dirs)
        >>> ax.format(title="Cubic IPF Triangle")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import stereonet as _stereonet

        return _stereonet.ipf_triangle(self, orientations, **kwargs)

    def smith(self, admittance: bool = False, vswr: Any = None, **kwargs: Any) -> Axes:
        """Configure this axes as a Smith chart and render its impedance grid.

        Parameters
        ----------
        admittance : bool, default False
            When ``True``, overlay rotated constant-conductance and
            constant-susceptance admittance circles.
        vswr : float, sequence of float, or None, optional
            Optional constant-VSWR circle value(s) (for example ``[1.5, 2.0, 3.0]``)
            drawn concentrically around the matched center.
        **kwargs : Any
            Grid styling keyword arguments forwarded to
            :func:`plotato.sci_proj.smith_grid`.

        Returns
        -------
        Axes
            This axes configured as a Smith chart.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> f = np.linspace(1.0, 5.0, 40)
        >>> z = 50.0 * (0.8 + 0.4 * f + 1j * (0.9 * f - 1.8 / f))
        >>> fig, ax = plt.subplots(refwidth=3.5)
        >>> ax.smith(admittance=True, vswr=[2.0, 3.0])
        >>> _ = ax.smith_impedance(z, z0=50.0, color="#2563eb")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import smith as _smith

        return _smith.smith_grid(self, admittance=admittance, vswr=vswr, **kwargs)

    def smith_impedance(
        self,
        z: Any,
        z0: float = 50.0,
        freqs: Any = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Plot a complex impedance sweep ``z`` normalized by ``z0`` on a Smith chart.

        Parameters
        ----------
        z : array-like of complex
            1D complex load impedance values ``R + jX`` in Ohms (or normalized
            impedances when ``z0=1.0``).
        z0 : float, default 50.0
            Characteristic reference impedance in Ohms used to compute
            reflection coefficients ``Gamma = (z - z0) / (z + z0)``.
        freqs : array-like of float or None, optional
            Optional frequency array matching ``z`` used to annotate frequency
            markers along the locus.
        **kwargs : Any
            Curve styling keyword arguments forwarded to
            :func:`plotato.sci_proj.smith_impedance`.

        Returns
        -------
        numpy.ndarray
            Complex reflection coefficient array ``Gamma`` matching ``z``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> freqs = np.linspace(1.0, 6.0, 45)
        >>> z = 50.0 * (0.6 + 0.25 * freqs + 1j * (0.5 * freqs - 1.2 / freqs))
        >>> fig, ax = plt.subplots(refwidth=3.5)
        >>> ax.smith(vswr=[2.0])
        >>> gamma = ax.smith_impedance(z, z0=50.0, freqs=freqs, color="#e11d48")
        >>> assert gamma.shape == freqs.shape and "<svg" in fig.to_svg()
        """
        from .sci_proj import smith as _smith

        return _smith.smith_impedance(self, z, z0=z0, freqs=freqs, **kwargs)

    def skewt(self, p_min: float = 100.0, p_max: float = 1050.0, **kwargs: Any) -> Axes:
        """Configure this axes as a Skew-T log-P atmospheric thermodynamic diagram.

        Parameters
        ----------
        p_min : float, default 100.0
            Upper pressure limit at the top of the diagram in hPa (mb).
        p_max : float, default 1050.0
            Surface pressure limit at the bottom of the diagram in hPa (mb).
        **kwargs : Any
            Thermodynamic background grid options forwarded to
            :func:`plotato.sci_proj.skewt_grid`.

        Returns
        -------
        Axes
            This axes configured with Skew-T log-P background adiabats and isotherms.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> p = np.array([1000.0, 850.0, 700.0, 500.0, 300.0, 200.0])
        >>> t = np.array([26.0, 16.0, 5.0, -14.0, -40.0, -56.0])
        >>> td = np.array([21.0, 12.0, -1.0, -24.0, -52.0, -68.0])
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> ax.skewt(p_min=150.0, p_max=1050.0)
        >>> _ = ax.skewt_sounding(p, t, dewpoint=td, parcel=True)
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import skewt as _skewt

        return _skewt.skewt_grid(self, p_min=p_min, p_max=p_max, **kwargs)

    def skewt_sounding(
        self,
        pressure: Any,
        temperature: Any,
        dewpoint: Any = None,
        parcel: bool = False,
        shade_cape: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Plot an atmospheric sounding profile on a Skew-T log-P diagram.

        Parameters
        ----------
        pressure : array-like of float
            Vertical pressure levels in hPa (mb), typically ordered from surface
            to upper troposphere.
        temperature : array-like of float
            Environmental air temperature profile in degrees Celsius matching
            ``pressure``.
        dewpoint : array-like of float or None, optional
            Optional dewpoint temperature profile in degrees Celsius matching
            ``pressure``.
        parcel : bool, default False
            When ``True``, compute and draw the lifted surface parcel trajectory.
        shade_cape : bool, default False
            When ``True``, shade positive (CAPE) and negative (CIN) buoyancy areas.
        **kwargs : Any
            Styling and wind-barb keyword arguments forwarded to
            :func:`plotato.sci_proj.skewt_sounding`.

        Returns
        -------
        SkewTSoundingSummary
            Summary dictionary with thermodynamic indices (LCL, LFC, EL, CAPE, CIN).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> p = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0])
        >>> temp = np.array([28.0, 22.0, 16.5, 5.5, -13.0, -39.0, -55.0])
        >>> dewp = np.array([22.0, 17.0, 12.0, 0.0, -23.0, -50.0, -66.0])
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> ax.skewt()
        >>> summary = ax.skewt_sounding(p, temp, dewpoint=dewp, parcel=True, shade_cape=True)
        >>> assert isinstance(summary, dict) and "<svg" in fig.to_svg()
        """
        from .sci_proj import skewt as _skewt

        return _skewt.skewt_sounding(
            self,
            pressure,
            temperature,
            dewpoint=dewpoint,
            parcel=parcel,
            shade_cape=shade_cape,
            **kwargs,
        )

    def poincare(self, distance_rings: Any = None, **kwargs: Any) -> Axes:
        """Configure this axes as a Poincare disk and draw its hyperbolic grid.

        Parameters
        ----------
        distance_rings : sequence of float or None, optional
            Hyperbolic geodesic radii (in hyperbolic distance units) at which
            to draw concentric reference rings inside the unit Poincare disk.
        **kwargs : Any
            Unit-circle and tiling options forwarded to
            :func:`plotato.sci_proj.poincare_grid`.

        Returns
        -------
        Axes
            This axes configured as a Poincare hyperbolic disk.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.4)
        >>> ax.poincare(distance_rings=[1.0, 2.0, 3.0])
        >>> pts = [(0.0, 0.0), (0.45, 0.25), (-0.42, 0.35)]
        >>> ax.poincare_geodesics([(pts[0], pts[1]), (pts[1], pts[2])])
        >>> ax.poincare_nodes(pts, labels=["Root", "A", "B"])
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import poincare as _poincare

        return _poincare.poincare_grid(self, distance_rings=distance_rings, **kwargs)

    def poincare_geodesics(self, edges: Any, **kwargs: Any) -> Axes:
        """Plot hyperbolic geodesic arcs between point pairs in the Poincare disk.

        Parameters
        ----------
        edges : sequence of tuple
            Sequence of endpoint pairs ``((x0, y0), (x1, y1))`` or complex-number
            pairs strictly inside the open unit disk ``|z| < 1``.
        **kwargs : Any
            Curve styling keyword arguments forwarded to
            :func:`plotato.sci_proj.poincare_geodesics`.

        Returns
        -------
        Axes
            This Poincare disk axes handle for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.4)
        >>> ax.poincare(distance_rings=[1.0, 2.0])
        >>> edges = [((0.0, 0.0), (0.5, 0.2)), ((0.5, 0.2), (-0.3, 0.6)), ((-0.3, 0.6), (-0.5, -0.3))]
        >>> ax.poincare_geodesics(edges, color="#0ea5e9", linewidth=1.6)
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import poincare as _poincare

        return _poincare.poincare_geodesics(self, edges, **kwargs)

    def poincare_nodes(self, points: Any, labels: Any = None, **kwargs: Any) -> Axes:
        """Plot hyperbolic nodes and optional annotations in the Poincare disk.

        Parameters
        ----------
        points : array-like of float or complex
            Sequence of 2D ``(x, y)`` coordinates or complex numbers strictly
            inside the open unit disk ``|z| < 1``.
        labels : sequence of str or None, optional
            Optional node text labels matching ``points`` in length.
        **kwargs : Any
            Marker and label styling keyword arguments forwarded to
            :func:`plotato.sci_proj.poincare_nodes`.

        Returns
        -------
        Axes
            This Poincare disk axes handle for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.4)
        >>> ax.poincare(distance_rings=[1.0, 2.0])
        >>> nodes = [(0.0, 0.0), (0.45, 0.15), (-0.38, 0.42), (0.12, -0.55)]
        >>> ax.poincare_nodes(nodes, labels=["O", "u", "v", "w"], color="#e11d48")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import poincare as _poincare

        return _poincare.poincare_nodes(self, points, labels=labels, **kwargs)

    def quaternary(
        self,
        labels: Sequence[str] | None = ("A", "B", "C", "D"),
        azim: float = 35.0,
        elev: float = 22.0,
        **kwargs: Any,
    ) -> Axes:
        """Configure this axes as a 4-component quaternary tetrahedral diagram.

        Parameters
        ----------
        labels : sequence of 4 str or None, default ("A", "B", "C", "D")
            Vertex names for the four simplex end-members ``(A, B, C, D)``.
        azim : float, default 35.0
            Camera azimuth viewing angle in degrees.
        elev : float, default 22.0
            Camera elevation viewing angle in degrees.
        **kwargs : Any
            Wireframe and face styling keyword arguments forwarded to
            :func:`plotato.sci_proj.quaternary_frame`.

        Returns
        -------
        Axes
            This axes configured as a projected 3D quaternary tetrahedron.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(5)
        >>> comp = rng.dirichlet([2.0, 2.0, 2.0, 2.0], size=20)
        >>> fig, ax = plt.subplots(refwidth=3.6)
        >>> ax.quaternary(labels=("Fe", "Cr", "Ni", "Mn"), azim=38.0, elev=24.0)
        >>> ax.quaternary_scatter(comp[:, 0], comp[:, 1], comp[:, 2], comp[:, 3], color="#2563eb")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import quaternary as _quaternary

        return _quaternary.quaternary_frame(
            self, labels=labels, azim=azim, elev=elev, **kwargs
        )

    def quaternary_scatter(self, a: Any, b: Any, c: Any, d: Any, **kwargs: Any) -> Any:
        """Plot 4-component quaternary compositions as depth-sorted scatter points.

        Parameters
        ----------
        a : array-like of float
            Composition weights or fractions for vertex A (auto-normalized with
            ``b``, ``c``, and ``d`` to sum to 1).
        b : array-like of float
            Composition weights or fractions for vertex B matching ``a``.
        c : array-like of float
            Composition weights or fractions for vertex C matching ``a``.
        d : array-like of float
            Composition weights or fractions for vertex D matching ``a``.
        **kwargs : Any
            Scatter styling options forwarded to
            :func:`plotato.sci_proj.quaternary_scatter`.

        Returns
        -------
        Mappable or Axes
            Color-mapped ``Mappable`` when ``c``/color values are supplied, or
            this quaternary ``Axes`` instance otherwise.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(19)
        >>> comp = rng.dirichlet([1.5, 2.0, 1.8, 1.2], size=24)
        >>> fig, ax = plt.subplots(refwidth=3.6)
        >>> ax.quaternary(labels=("A", "B", "C", "D"))
        >>> ax.quaternary_scatter(comp[:, 0], comp[:, 1], comp[:, 2], comp[:, 3], color="#0284c7")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import quaternary as _quaternary

        return _quaternary.quaternary_scatter(self, a, b, c, d, **kwargs)

    def quaternary_line(self, a: Any, b: Any, c: Any, d: Any, **kwargs: Any) -> Any:
        """Plot a 4-component quaternary composition path inside the tetrahedron.

        Parameters
        ----------
        a : array-like of float
            Ordered composition trajectory values for vertex A (normalized with
            ``b``, ``c``, and ``d``).
        b : array-like of float
            Ordered composition trajectory values for vertex B matching ``a``.
        c : array-like of float
            Ordered composition trajectory values for vertex C matching ``a``.
        d : array-like of float
            Ordered composition trajectory values for vertex D matching ``a``.
        **kwargs : Any
            Line styling options forwarded to
            :func:`plotato.sci_proj.quaternary_line`.

        Returns
        -------
        Axes
            This quaternary axes handle for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 1.0, 30)
        >>> fig, ax = plt.subplots(refwidth=3.6)
        >>> ax.quaternary(labels=("A", "B", "C", "D"))
        >>> ax.quaternary_line(0.6 * (1.0 - t) + 0.1, 0.2 + 0.3 * t, 0.1 + 0.4 * t, 0.1 + 0.2 * t, color="#dc2626")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import quaternary as _quaternary

        return _quaternary.quaternary_line(self, a, b, c, d, **kwargs)

    def broken_axis(
        self,
        xlims: Sequence[Any] | np.ndarray | None = None,
        ylims: Sequence[Any] | np.ndarray | None = None,
        *,
        wspace: float | str = 0.05,
        hspace: float | str = 0.05,
        d: float | None = 0.015,
        diag_size: float | None = None,
        tilt: float | None = None,
        width_ratios: Sequence[float] | None = None,
        height_ratios: Sequence[float] | None = None,
        despine: bool | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        grid: bool | None = None,
        xscale: Any = None,
        yscale: Any = None,
        apply_ratios: bool = True,
        **format_kw: Any,
    ) -> Any:
        """Convert this empty axes slot into an embedded :class:`BrokenAxes`.

        Subdivides only this axes' local ``[0..1, 0..1]`` slot into isolated
        broken-axis child sub-axes without disturbing the parent figure handle,
        sibling axes, parent grid ratios, or existing guide queues.

        Parameters
        ----------
        xlims : sequence of (lo, hi) tuples, ndarray, or None, optional
            Disjoint horizontal data intervals ``[(x0_lo, x0_hi), (x1_lo, x1_hi), ...]``
            defining horizontal axis breaks.
        ylims : sequence of (lo, hi) tuples, ndarray, or None, optional
            Disjoint vertical data intervals ``[(y0_lo, y0_hi), (y1_lo, y1_hi), ...]``
            defining vertical axis breaks.
        wspace : float or str, default 0.05
            Horizontal gap between adjacent broken-axis child columns.
        hspace : float or str, default 0.05
            Vertical gap between adjacent broken-axis child rows.
        d : float or None, default 0.015
            Diagonal break-slash mark size as a fraction of child axes size
            (pass ``0`` or ``None`` to suppress slashes).
        diag_size : float or None, optional
            Alias overriding ``d`` for diagonal break-slash size.
        tilt : float or None, optional
            Angle in degrees for the diagonal break-slash marks.
        width_ratios : sequence of float or None, optional
            Explicit relative column widths overriding span-proportional widths.
        height_ratios : sequence of float or None, optional
            Explicit relative row heights overriding span-proportional heights.
        despine : bool or None, optional
            Hide outer top/right spines on the assembled broken-axis frame.
        xlabel : str or None, optional
            Shared horizontal axis label centered beneath all child columns.
        ylabel : str or None, optional
            Shared vertical axis label centered beside all child rows.
        title : str or None, optional
            Optional title centered above the broken-axis grid.
        grid : bool or None, optional
            Enable or disable background gridlines on all child sub-axes.
        xscale : str, Scale, or None, optional
            Axis scale specification (such as ``"linear"`` or ``"log"``) applied
            across horizontal child sub-axes.
        yscale : str, Scale, or None, optional
            Axis scale specification (such as ``"linear"`` or ``"log"``) applied
            across vertical child sub-axes.
        apply_ratios : bool, default True
            When ``True``, size child sub-axes proportionally to each interval's
            data span unless explicit ratios are provided.
        **format_kw : Any
            Additional ``ax.format(...)`` keyword arguments forwarded to the
            broken-axis container.

        Returns
        -------
        BrokenAxes
            Embedded ``BrokenAxes`` controller mirroring plotting calls across
            all broken sub-axes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 20), np.linspace(95.0, 100.0, 20)])
        >>> y = np.sin(x) + 0.02 * x
        >>> fig, ax = plt.subplots(refwidth=4.0)
        >>> bax = ax.broken_axis(xlims=[(0.0, 5.5), (94.5, 100.0)], xlabel="Time ($t$)", ylabel="Signal ($y$)")
        >>> bax.plot(x, y, color="#2563eb")
        >>> assert "<svg" in fig.to_svg()
        """
        from .sci_proj import broken_axis as _broken_axis

        return _broken_axis.broken_axes_in_axes(
            self,
            xlims=xlims,
            ylims=ylims,
            wspace=wspace,
            hspace=hspace,
            d=d,
            diag_size=diag_size,
            tilt=tilt,
            width_ratios=width_ratios,
            height_ratios=height_ratios,
            despine=despine,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            grid=grid,
            xscale=xscale,
            yscale=yscale,
            apply_ratios=apply_ratios,
            **format_kw,
        )

    broken_axes = broken_axis

    def energy_diagram(self, states_or_pathways: Any, **kwargs: Any) -> Axes:
        """Draw a reaction coordinate energy-level diagram.

        Parameters
        ----------
        states_or_pathways : sequence of EnergyState, EnergyPathway, tuple, or Mapping
            Reaction intermediates and transition states specified as
            ``EnergyState`` / ``EnergyPathway`` objects, ``(label, energy)``
            tuples, or dictionaries describing one or more pathways.
        **kwargs : Any
            Connector, bracket, and styling keyword arguments forwarded to
            :func:`plotato.chem.energy_diagram`.

        Returns
        -------
        Axes
            This axes handle with rendered energy levels and connectors.

        Examples
        --------
        >>> import plotato as plt
        >>> states = [("Reactants", 0.0), ("TS1", 18.5), ("Intermediate", 6.2), ("Products", -9.4)]
        >>> fig, ax = plt.subplots(refwidth=4.0)
        >>> ax.energy_diagram(states, ylabel=r"Free Energy ($\\Delta G$, kcal/mol)")
        >>> ax.format(title="Reaction Coordinate Diagram")
        >>> assert "<svg" in fig.to_svg()
        """
        from .chem import energy as _energy

        return _energy.energy_diagram(self, states_or_pathways, **kwargs)

    def spectrum(self, x: Any, y: Any, kind: str = "nmr", **kwargs: Any) -> Any:
        """Plot a chemical spectrum dispatched by ``kind`` (NMR, IR, MS, or generic).

        Parameters
        ----------
        x : array-like of float
            Spectral abscissa array (chemical shift in ppm, wavenumber in
            cm^-1, m/z, or wavelength in nm depending on ``kind``).
        y : array-like of float
            Measured spectral intensity or transmittance array matching ``x``.
        kind : {'nmr', 'ir', 'ms', 'uvvis', 'raman', 'xrd', 'generic'}, default 'nmr'
            Spectroscopy modality selecting default axis orientation, labels,
            and specialized peak/band annotations.
        **kwargs : Any
            Modality-specific plotting keyword arguments forwarded to
            :func:`plotato.chem.spectrum`.

        Returns
        -------
        dict
            Modality-specific spectrum result dictionary containing axis metadata
            and detected/annotated features.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> ppm = np.linspace(0.5, 9.5, 400)
        >>> intensity = np.exp(-((ppm - 7.26) / 0.08) ** 2) + 0.7 * np.exp(-((ppm - 2.15) / 0.10) ** 2)
        >>> fig, ax = plt.subplots(refwidth=4.2)
        >>> res = ax.spectrum(ppm, intensity, kind="nmr")
        >>> assert isinstance(res, dict) and "<svg" in fig.to_svg()
        """
        from .chem import spectroscopy as _spectroscopy

        return _spectroscopy.spectrum(self, x, y, kind=kind, **kwargs)

    def nmr_spectrum(self, ppm: Any, intensity: Any, **kwargs: Any) -> Any:
        """Plot an NMR spectrum with chemical-shift axis, peaks, and integrals.

        Parameters
        ----------
        ppm : array-like of float
            1D chemical shift axis in parts per million (displayed inverted from
            high to low ppm by convention).
        intensity : array-like of float
            1D NMR resonance intensity values matching ``ppm``.
        **kwargs : Any
            Peak picking, multiplet, and integral options forwarded to
            :func:`plotato.chem.nmr_spectrum`.

        Returns
        -------
        NmrSpectrumResult
            Result dictionary summarizing detected peaks and rendered annotations.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> ppm = np.linspace(0.5, 8.5, 500)
        >>> spec = 1.0 * np.exp(-((ppm - 7.26) / 0.06) ** 2) + 0.6 * np.exp(-((ppm - 3.72) / 0.08) ** 2)
        >>> fig, ax = plt.subplots(refwidth=4.2)
        >>> res = ax.nmr_spectrum(ppm, spec, peaks=True)
        >>> assert isinstance(res, dict) and "<svg" in fig.to_svg()
        """
        from .chem import spectroscopy as _spectroscopy

        return _spectroscopy.nmr_spectrum(self, ppm, intensity, **kwargs)

    def ir_spectrum(self, wavenumber: Any, signal: Any, **kwargs: Any) -> Any:
        """Plot an IR spectrum with diagnostic functional-group bands.

        Parameters
        ----------
        wavenumber : array-like of float
            1D infrared wavenumber axis in cm^-1 (displayed inverted from
            4000 to 400 cm^-1 by convention).
        signal : array-like of float
            1D percent transmittance or absorbance values matching ``wavenumber``.
        **kwargs : Any
            Functional-group band shading and split-scale options forwarded to
            :func:`plotato.chem.ir_spectrum`.

        Returns
        -------
        IrSpectrumResult
            Result dictionary with peak positions and band annotations.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> wn = np.linspace(400.0, 4000.0, 500)
        >>> trans = 95.0 - 55.0 * np.exp(-((wn - 1715.0) / 35.0) ** 2) - 40.0 * np.exp(-((wn - 3350.0) / 140.0) ** 2)
        >>> fig, ax = plt.subplots(refwidth=4.2)
        >>> res = ax.ir_spectrum(wn, trans)
        >>> assert isinstance(res, dict) and "<svg" in fig.to_svg()
        """
        from .chem import spectroscopy as _spectroscopy

        return _spectroscopy.ir_spectrum(self, wavenumber, signal, **kwargs)

    def ms_mirror(
        self,
        mz_top: Any,
        int_top: Any,
        mz_bot: Any,
        int_bot: Any,
        **kwargs: Any,
    ) -> Any:
        """Plot a head-to-tail mass spectrum mirror comparison with cosine similarity.

        Parameters
        ----------
        mz_top : array-like of float
            Mass-to-charge ``m/z`` values for the query (upper) spectrum.
        int_top : array-like of float
            Peak intensities for the query (upper) spectrum matching ``mz_top``.
        mz_bot : array-like of float
            Mass-to-charge ``m/z`` values for the reference (lower) spectrum.
        int_bot : array-like of float
            Peak intensities for the reference (lower) spectrum matching ``mz_bot``.
        **kwargs : Any
            Matching tolerance, neutral-loss annotation, and styling keyword
            arguments forwarded to :func:`plotato.chem.ms_mirror`.

        Returns
        -------
        MsMirrorResult
            Result dictionary containing cosine similarity and matched peak pairs.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> mz_q = np.array([77.0, 105.0, 122.0, 150.0, 195.0])
        >>> int_q = np.array([25.0, 100.0, 48.0, 32.0, 65.0])
        >>> mz_r = np.array([77.0, 105.0, 122.0, 162.0, 195.0])
        >>> int_r = np.array([28.0, 96.0, 52.0, 18.0, 61.0])
        >>> fig, ax = plt.subplots(refwidth=4.2)
        >>> res = ax.ms_mirror(mz_q, int_q, mz_r, int_r)
        >>> assert res["cosine_similarity"] > 0.8 and "<svg" in fig.to_svg()
        """
        from .chem import spectroscopy as _spectroscopy

        return _spectroscopy.ms_mirror(self, mz_top, int_top, mz_bot, int_bot, **kwargs)

    def cyclic_voltammetry(self, potential: Any, current: Any, **kwargs: Any) -> Any:
        """Plot a cyclic voltammogram with sweep arrows and peak annotations.

        Parameters
        ----------
        potential : array-like of float
            Applied electrode potential sequence ``E`` (in Volts) tracing the
            forward and reverse voltammetric sweep.
        current : array-like of float
            Measured Faradaic/capacitive current sequence ``I`` (in mA or uA)
            matching ``potential``.
        **kwargs : Any
            Convention (IUPAC/US), peak detection, and sweep-arrow options
            forwarded to :func:`plotato.chem.cyclic_voltammetry`.

        Returns
        -------
        CyclicVoltammetryResult
            Result dictionary with anodic/cathodic peak potentials and currents.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> s = np.linspace(0.0, 2.0 * np.pi, 180)
        >>> pot = 0.25 + 0.55 * np.sin(s)
        >>> cur = 0.8 * np.exp(-((pot - 0.32) / 0.10) ** 2) * (np.cos(s) >= 0) - 0.75 * np.exp(-((pot - 0.22) / 0.10) ** 2) * (np.cos(s) < 0)
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> res = ax.cyclic_voltammetry(pot, cur, convention="iupac")
        >>> assert isinstance(res, dict) and "<svg" in fig.to_svg()
        """
        from .chem import electrochem as _electrochem

        return _electrochem.cyclic_voltammetry(self, potential, current, **kwargs)

    def nyquist(self, z_real: Any, z_imag: Any = None, **kwargs: Any) -> Any:
        """Plot an electrochemical impedance spectroscopy (EIS) Nyquist plot.

        Parameters
        ----------
        z_real : array-like of float or complex
            Real impedance component ``Z'`` in Ohms, or a 1D complex impedance
            array ``Z = Z' + j Z''`` when ``z_imag`` is omitted.
        z_imag : array-like of float or None, optional
            Imaginary impedance component ``Z''`` in Ohms (plotted as ``-Z''``
            on the vertical axis by EIS convention) matching ``z_real``.
        **kwargs : Any
            Randles fit, frequency callouts, and styling options forwarded to
            :func:`plotato.chem.nyquist`.

        Returns
        -------
        NyquistResult
            Result dictionary with fitted circuit parameters and frequency callouts.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> freqs = np.logspace(4, -1, 60)
        >>> omega = 2.0 * np.pi * freqs
        >>> z = 12.0 + 85.0 / (1.0 + 1j * omega * 85.0 * 2.5e-5)
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> res = ax.nyquist(z.real, z.imag, freqs=freqs)
        >>> assert isinstance(res, dict) and "<svg" in fig.to_svg()
        """
        from .chem import electrochem as _electrochem

        return _electrochem.nyquist(self, z_real, z_imag=z_imag, **kwargs)

    def arrhenius(self, temp_k: Any, rate_k: Any, **kwargs: Any) -> Any:
        """Plot an Arrhenius or Eyring kinetics fit with activation-energy badge.

        Parameters
        ----------
        temp_k : array-like of float
            Absolute reaction temperatures ``T`` in Kelvin (strictly positive).
        rate_k : array-like of float
            Measured positive rate constants ``k(T)`` matching ``temp_k``.
        **kwargs : Any
            Fit mode (``"arrhenius"`` or ``"eyring"``), units, and styling
            options forwarded to :func:`plotato.chem.arrhenius`.

        Returns
        -------
        ArrheniusResult
            Result dictionary containing activation energy ``Ea``, pre-exponential
            factor ``A``, and regression R^2.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> temps = np.array([290.0, 305.0, 320.0, 335.0, 350.0, 365.0])
        >>> rates = 1.4e9 * np.exp(-52000.0 / (8.314462618 * temps))
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> res = ax.arrhenius(temps, rates, mode="arrhenius")
        >>> assert res["r_squared"] > 0.99 and "<svg" in fig.to_svg()
        """
        from .chem import electrochem as _electrochem

        return _electrochem.arrhenius(self, temp_k, rate_k, **kwargs)

    def tie_line(
        self, p1: Any, p2: Any, x0: Any = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Draw a binary or ternary phase-diagram tie line with lever-rule fractions.

        Parameters
        ----------
        p1 : tuple of 2 or 3 floats
            Coexisting phase-1 endpoint coordinates ``(x1, y1)`` on a binary
            diagram or barycentric ``(t1, l1, r1)`` on a ternary simplex.
        p2 : tuple of 2 or 3 floats
            Coexisting phase-2 endpoint coordinates matching the dimensionality
            of ``p1``.
        x0 : float, tuple of floats, or None, optional
            Optional bulk composition point lying along the tie line used to
            compute and annotate lever-rule phase fractions.
        **kwargs : Any
            Line, endpoint-marker, and label styling options forwarded to
            :func:`plotato.chem.tie_line`.

        Returns
        -------
        dict
            Dictionary containing endpoints and computed lever-rule fractions.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.8)
        >>> ax.plot([0.1, 0.25, 0.5, 0.75, 0.9], [310.0, 390.0, 440.0, 385.0, 305.0], color="#475569")
        >>> res = ax.tie_line((0.20, 365.0), (0.80, 365.0), x0=(0.44, 365.0))
        >>> ax.format(xlabel="Mole fraction ($x_B$)", ylabel="Temperature ($T$, K)")
        >>> assert isinstance(res, dict) and "<svg" in fig.to_svg()
        """
        from .chem import phase_mol as _phase_mol

        return _phase_mol.tie_line(self, p1, p2, x0=x0, **kwargs)

    def molecule2d(self, atoms_or_preset: Any, bonds: Any = None, **kwargs: Any) -> Any:
        """Render a 2D skeletal chemical structure on this axes or as an inset.

        Parameters
        ----------
        atoms_or_preset : str or sequence of tuple or Mapping
            Built-in preset molecule name (for example ``"benzene"``,
            ``"caffeine"``, ``"aspirin"``) or explicit atom coordinate records.
        bonds : sequence of tuple or None, optional
            Optional bond connectivity records ``(i, j, order)`` when supplying
            explicit atom coordinates instead of a preset name.
        **kwargs : Any
            Inset placement, scaling, and styling options forwarded to
            :func:`plotato.chem.molecule2d`.

        Returns
        -------
        Axes
            Axes handle hosting the rendered 2D molecular structure.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.4)
        >>> ax.molecule2d("caffeine")
        >>> ax.format(title="Caffeine 2D Skeletal Structure")
        >>> svg = fig.to_svg()
        >>> assert "<svg" in svg
        """
        from .chem import phase_mol as _phase_mol

        return _phase_mol.molecule2d(self, atoms_or_preset, bonds=bonds, **kwargs)

    def stat_annotate(self, pairs: Any, **kwargs: Any) -> list[Any]:
        """Add publication-grade statistical significance brackets to this axes.

        Delegates to :func:`plotato.bio.stat_annotate` with this axes as the
        target, automatically stacking pairwise comparison brackets and computing
        Welch's t-test or Mann-Whitney U p-values in pure Rust.

        Parameters
        ----------
        pairs : sequence of tuple or Mapping
            Pairwise comparisons to annotate as ``(g1, g2)``,
            ``(g1, g2, pvalue_or_label[, y])``, or dicts with ``x1``/``x2``
            (or ``group1``/``group2``) keys.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.stat_annotate`
            (for example ``groups``, ``data``, ``x``, ``y``, ``hue``, ``test``,
            ``correction``, ``format``, ``hide_ns``, and styling options).

        Returns
        -------
        list of StatBracketResult
            Resolved bracket coordinates, p-values, and formatted text labels.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(27)
        >>> cohorts = {
        ...     "Vehicle": rng.normal(12.0, 2.0, size=24),
        ...     "Low Dose": rng.normal(15.2, 2.1, size=24),
        ...     "High Dose": rng.normal(19.5, 2.0, size=24),
        ... }
        >>> fig, ax = plt.subplots(figsize=(5.4, 3.8))
        >>> ax.boxplot(list(cohorts.values()), labels=list(cohorts.keys()))
        >>> ax.stat_annotate(
        ...     [("Vehicle", "Low Dose"), ("Vehicle", "High Dose")],
        ...     groups=cohorts,
        ...     correction="holm",
        ...     format="both",
        ... )
        >>> ax.format(title="Cytokine Response Comparison", ylabel=r"IL-6 ($c$, pg/mL)")
        >>> fig.save("ax_stat_annotate.svg")
        """
        from .bio import stat_brackets as _stat_brackets

        return _stat_brackets.stat_annotate(self, pairs, **kwargs)

    def kaplan_meier(self, *args: Any, **kwargs: Any) -> Any:
        """Plot Kaplan-Meier survival curves with Greenwood CI bands and log-rank test.

        Delegates to :func:`plotato.bio.kaplan_meier` targeting this axes,
        rendering step survival curves, right-censor ticks, confidence bands,
        median drop-lines, and an optional aligned number-at-risk panel.

        Parameters
        ----------
        *args : Any
            Positional survival inputs forwarded to :func:`plotato.bio.kaplan_meier`,
            such as ``(times, events[, group])``, a tabular DataFrame, or a
            pre-grouped cohort mapping/sequence.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.kaplan_meier`
            (such as ``groups``, ``data``, ``time``, ``event``, ``group``,
            ``risk_table``, ``ci``, ``logrank``, ``median``, and styling options).

        Returns
        -------
        KaplanMeierResult
            Result object holding ``fig``, ``ax``, ``risk_ax``, ``curves``,
            ``log_rank_chi2``, ``log_rank_pvalue``, and ``at_risk_counts``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(42)
        >>> t_ctrl = rng.exponential(scale=13.0, size=50)
        >>> e_ctrl = rng.random(50) < 0.80
        >>> t_trt = rng.exponential(scale=25.0, size=50)
        >>> e_trt = rng.random(50) < 0.72
        >>> fig, ax = plt.subplots(figsize=(5.8, 4.0))
        >>> ax.kaplan_meier(
        ...     groups={"Control": (t_ctrl, e_ctrl), "Therapy": (t_trt, e_trt)},
        ...     risk_table=True,
        ...     title="Cohort Survival Curves",
        ...     xlabel="Follow-up time ($t$, months)",
        ...     ylabel="Survival probability ($S(t)$)",
        ... )
        >>> fig.save("ax_kaplan_meier.svg")
        """
        from .bio import survival_dose as _survival_dose

        return _survival_dose.kaplan_meier(self, *args, **kwargs)

    def dose_response(
        self, doses: Any = None, responses: Any = None, **kwargs: Any
    ) -> Any:
        r"""Plot 4-parameter logistic (Hill) dose-response curves on a log10 dose axis.

        Delegates to :func:`plotato.bio.dose_response` targeting this axes,
        fitting 4PL Hill curves in pure Rust and rendering smooth curves,
        replicate points, SD/SEM error bars, and IC50 drop-lines/badges.

        Parameters
        ----------
        doses : array-like of float, sequence, Mapping, str, or None, optional
            Strictly positive concentrations (1D array, per-curve list, column
            name in ``data``, or curve mapping/sequence when ``responses`` is ``None``).
        responses : array-like of float, 2D ndarray, sequence, str, or None, optional
            Measured responses aligned with ``doses`` (1D array, 2D multi-curve
            matrix, per-curve list, or column name in ``data``).
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.dose_response`
            (such as ``curves``, ``data``, ``group``, ``labels``, ``dose_unit``,
            ``show_ic50``, ``error_type``, and styling options).

        Returns
        -------
        DoseResponseResult
            Sequence-like container exposing ``fig``, ``ax``, ``fits``,
            ``ic50``, and ``ic50s``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(17)
        >>> conc = np.repeat(np.geomspace(1e-3, 1e2, 8), 3)
        >>> resp = 5.0 + 95.0 / (1.0 + (conc / 0.25) ** 1.35) + rng.normal(0.0, 2.5, conc.size)
        >>> fig, ax = plt.subplots(figsize=(5.4, 3.6))
        >>> res = ax.dose_response(
        ...     conc,
        ...     resp,
        ...     labels="Kinase Inhibitor",
        ...     dose_unit="uM",
        ...     title="4PL Potency Curve",
        ...     xlabel=r"Concentration ($c$, $\mu$M)",
        ...     ylabel="Relative viability (%)",
        ... )
        >>> fig.save("ax_dose_response.svg")
        """
        from .bio import survival_dose as _survival_dose

        return _survival_dose.dose_response(self, doses, responses, **kwargs)

    def manhattan(
        self, chroms: Any, positions: Any, pvalues: Any, **kwargs: Any
    ) -> Axes:
        r"""Plot a GWAS Manhattan plot across chromosomes.

        Delegates to :func:`plotato.bio.manhattan` targeting this axes, plotting
        ``-log10(p)`` association significance across chromosomes with alternating
        colors, threshold lines, and clumped lead-variant labels.

        Parameters
        ----------
        chroms : sequence of str or int, 1D ndarray, or str
            Chromosome identifiers per variant (length ``N``) or column name in ``data``.
        positions : array-like of float or str
            Base-pair coordinates per variant (length ``N``) or column name in ``data``.
        pvalues : array-like of float or str
            Two-sided GWAS p-values in ``(0, 1]`` (length ``N``) or column name in ``data``.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.manhattan` (such as
            ``labels``, ``data``, ``chrom_order``, ``genome_wide_p``,
            ``suggestive_p``, ``top_n_labels``, ``colors``, and axes formatting).

        Returns
        -------
        Axes
            This axes with the Manhattan plot layers added.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(42)
        >>> chroms = np.repeat([f"chr{i}" for i in range(1, 7)], 100)
        >>> pos = np.tile(np.linspace(1e5, 6e7, 100), 6)
        >>> pvals = rng.uniform(1e-4, 1.0, size=chroms.size)
        >>> pvals[145:149] = np.array([2e-9, 5e-12, 8e-10, 9e-9])
        >>> labels = [""] * chroms.size
        >>> labels[146] = "APOE"
        >>> fig, ax = plt.subplots(figsize=(7.2, 3.2))
        >>> ax.manhattan(
        ...     chroms,
        ...     pos,
        ...     pvals,
        ...     labels=labels,
        ...     title="GWAS Association Scan",
        ...     xlabel="Chromosome",
        ...     ylabel=r"Significance ($-\log_{10} p$)",
        ... )
        >>> fig.save("ax_manhattan.svg")
        """
        from .bio import genomics as _genomics

        return _genomics.manhattan(self, chroms, positions, pvalues, **kwargs)

    def miami(
        self,
        chroms: Any,
        positions: Any,
        p_top: Any,
        p_bottom: Any,
        **kwargs: Any,
    ) -> Axes:
        r"""Plot a mirrored GWAS Miami plot comparing two traits across chromosomes.

        Delegates to :func:`plotato.bio.miami` targeting this axes, rendering
        ``+log10(1 / p_top)`` above and ``-log10(1 / p_bottom)`` below a shared
        chromosomal coordinate axis.

        Parameters
        ----------
        chroms : sequence of str or int, 1D ndarray, or str
            Chromosome identifiers for the upper trait (and lower trait unless
            ``chroms_bottom`` is provided), or a column name in ``data``.
        positions : array-like of float or str
            Base-pair coordinates for the upper trait (and lower trait unless
            ``positions_bottom`` is provided), or a column name in ``data``.
        p_top : array-like of float or str
            Association p-values in ``(0, 1]`` for the upper trait, or column name in ``data``.
        p_bottom : array-like of float or str
            Association p-values in ``(0, 1]`` for the lower trait, or column name in ``data``.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.miami` (such as
            ``labels_top``, ``labels_bottom``, ``top_label``, ``bottom_label``,
            ``data``, ``genome_wide_p``, and styling options).

        Returns
        -------
        Axes
            This axes with both mirrored Miami panels added.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(7)
        >>> chroms = np.repeat([f"chr{i}" for i in range(1, 6)], 90)
        >>> pos = np.tile(np.linspace(1e5, 5e7, 90), 5)
        >>> p_a = rng.uniform(1e-4, 1.0, size=chroms.size)
        >>> p_b = rng.uniform(1e-4, 1.0, size=chroms.size)
        >>> p_a[120:123] = np.array([1e-11, 3e-10, 4e-9])
        >>> p_b[310:313] = np.array([2e-10, 6e-12, 8e-9])
        >>> fig, ax = plt.subplots(figsize=(7.2, 4.0))
        >>> ax.miami(
        ...     chroms,
        ...     pos,
        ...     p_a,
        ...     p_b,
        ...     top_label="Trait A",
        ...     bottom_label="Trait B",
        ...     title="Two-Trait Mirrored GWAS",
        ...     ylabel=r"Signed significance ($\pm\log_{10} p$)",
        ... )
        >>> fig.save("ax_miami.svg")
        """
        from .bio import genomics as _genomics

        return _genomics.miami(self, chroms, positions, p_top, p_bottom, **kwargs)

    def dotplot(self, pct_expressed: Any, mean_expr: Any, **kwargs: Any) -> Mappable:
        r"""Plot a single-cell gene expression dot plot.

        Delegates to :func:`plotato.bio.dotplot` targeting this axes, mapping
        percentage of expressing cells to dot area and mean expression to dot color.

        Parameters
        ----------
        pct_expressed : 2D ndarray, 1D ndarray, pandas.DataFrame, or polars.DataFrame
            Percentage of expressing cells in ``[0, 100]`` with shape
            ``(n_groups, n_genes)`` (or flattened 1D array with explicit
            ``groups`` and ``genes``).
        mean_expr : 2D ndarray, 1D ndarray, pandas.DataFrame, or polars.DataFrame
            Mean expression matrix matching ``pct_expressed`` in shape, mapped to
            dot fill color.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.dotplot` (such as
            ``genes``, ``groups``, ``cmap``, ``colorbar``, ``cbar_label``,
            ``min_dot_size``, ``max_dot_size``, and axes formatting).

        Returns
        -------
        Mappable
            Color-mapped handle referencing the rendered dot matrix.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(11)
        >>> groups = ["CD4 T", "CD8 T", "B cell", "Monocyte"]
        >>> genes = ["CD3D", "CD8A", "MS4A1", "LYZ", "HLA-DRA"]
        >>> pct = np.array([
        ...     [90, 10, 3, 5, 18],
        ...     [86, 84, 2, 4, 15],
        ...     [4, 2, 95, 6, 92],
        ...     [5, 3, 4, 94, 88],
        ... ], dtype=float)
        >>> expr = np.clip(pct / 35.0 + rng.normal(0.0, 0.12, size=pct.shape), 0.0, 3.0)
        >>> fig, ax = plt.subplots(figsize=(6.0, 3.4))
        >>> ax.dotplot(pct, expr, genes=genes, groups=groups, cmap="Magma", colorbar="r", title="PBMC Markers")
        >>> fig.save("ax_dotplot.svg")
        """
        from .bio import genomics as _genomics

        return _genomics.dotplot(self, pct_expressed, mean_expr, **kwargs)

    def gene_track(self, exons: Any, **kwargs: Any) -> Axes:
        """Plot a genomic exon/intron gene model with optional splice junctions and coverage.

        Delegates to :func:`plotato.bio.gene_track` targeting this axes, drawing
        CDS/UTR exon blocks, directional intron chevrons, RNA-seq read coverage,
        and Sashimi splice-junction arcs.

        Parameters
        ----------
        exons : sequence, 2D ndarray, pandas.DataFrame, or polars.DataFrame
            Exon coordinates as ``(start, end[, kind])`` tuples, dicts with
            ``start``/``end``/``kind``, a ``(N, >=2)`` array, or a DataFrame.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.gene_track` (such
            as ``strand``, ``junctions``, ``coverage``, ``gene_name``,
            ``exon_color``, ``utr_color``, and axes formatting).

        Returns
        -------
        Axes
            This axes with the transcript model and optional Sashimi layers added.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> exons = [(1000, 1350, "utr"), (1350, 1950, "cds"), (2900, 3550, "cds"), (4500, 5100, "cds")]
        >>> junctions = [(1950, 2900, 72), (3550, 4500, 68), (1950, 4500, 18)]
        >>> pos = np.linspace(900, 5200, 200)
        >>> depth = np.where((pos >= 1350) & (pos <= 1950), 50.0, np.where((pos >= 2900) & (pos <= 3550), 42.0, 4.0))
        >>> fig, ax = plt.subplots(figsize=(7.0, 2.8))
        >>> ax.gene_track(
        ...     exons,
        ...     strand="+",
        ...     junctions=junctions,
        ...     coverage=(pos, depth),
        ...     gene_name="BRCA1-201",
        ...     xlabel="Genomic coordinate (bp)",
        ...     ylabel="Read depth (reads)",
        ... )
        >>> fig.save("ax_gene_track.svg")
        """
        from .bio import genomics as _genomics

        return _genomics.gene_track(self, exons, **kwargs)

    def seqlogo(self, matrix: Any, **kwargs: Any) -> Axes:
        r"""Plot a DNA, RNA, or protein information-content sequence logo.

        Delegates to :func:`plotato.bio.seqlogo` targeting this axes, stacking
        vector residue glyphs scaled by Shannon information content in bits.

        Parameters
        ----------
        matrix : 2D ndarray, pandas.DataFrame, or polars.DataFrame
            Position frequency, probability, or count matrix of shape
            ``(n_positions, n_symbols)`` matching ``alphabet``.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.seqlogo` (such as
            ``alphabet``, ``start_position``, ``position_labels``,
            ``sample_size``, ``custom_colors``, and axes formatting).

        Returns
        -------
        Axes
            This axes with the sequence logo glyphs added.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> ppm = np.array([
        ...     [0.05, 0.03, 0.02, 0.90],
        ...     [0.92, 0.03, 0.03, 0.02],
        ...     [0.04, 0.02, 0.02, 0.92],
        ...     [0.88, 0.02, 0.02, 0.08],
        ...     [0.60, 0.05, 0.05, 0.30],
        ...     [0.85, 0.05, 0.05, 0.05],
        ... ])
        >>> fig, ax = plt.subplots(figsize=(5.6, 2.5))
        >>> ax.seqlogo(
        ...     ppm,
        ...     alphabet="dna",
        ...     sample_size=100,
        ...     title="Core Promoter Motif",
        ...     xlabel="Motif position (bp)",
        ...     ylabel=r"Information content ($I$, bits)",
        ... )
        >>> fig.save("ax_seqlogo.svg")
        """
        from .bio import genomics as _genomics

        return _genomics.seqlogo(self, matrix, **kwargs)

    def phylo_tree(self, newick: Any, **kwargs: Any) -> dict[str, tuple[float, float]]:
        """Render a phylogenetic tree from a Newick string or file.

        Delegates to :func:`plotato.bio.phylo_tree` targeting this axes, supporting
        rectangular phylograms, cladograms, and circular/fan layouts with clade
        highlights and bootstrap support annotations.

        Parameters
        ----------
        newick : str or os.PathLike
            Newick-formatted phylogenetic tree string or UTF-8 file path.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.phylo_tree` (such
            as ``layout``, ``ladderize``, ``use_branch_lengths``, ``highlights``,
            ``show_support``, ``align_tip_labels``, and ``show_scale_bar``).

        Returns
        -------
        dict of str to tuple of (float, float)
            Mapping from each tip label to its ``(x, y)`` coordinates on this axes.

        Examples
        --------
        >>> import plotato as plt
        >>> nwk = "(((Human:0.09,Chimp:0.10)99:0.14,Gorilla:0.22)96:0.20,(Mouse:0.32,Rat:0.28)95:0.18);"
        >>> highlights = [{"tips": ["Human", "Chimp", "Gorilla"], "color": "#0072B2", "label": "Primates"}]
        >>> fig, ax = plt.subplots(figsize=(6.0, 3.6))
        >>> coords = ax.phylo_tree(nwk, layout="rectangular", highlights=highlights, align_tip_labels=True)
        >>> fig.save("ax_phylo_tree.svg")
        """
        from .bio import phylogeny as _phylogeny

        return _phylogeny.phylo_tree(self, newick, **kwargs)

    def waterfall(self, changes: Any, **kwargs: Any) -> Any:
        r"""Plot an oncology RECIST tumor-response waterfall chart.

        Delegates to :func:`plotato.bio.waterfall` targeting this axes, sorting
        patients by best percentage tumor change with RECIST 1.1 coloring and
        threshold guidelines.

        Parameters
        ----------
        changes : array-like of float, Mapping, DataFrame, or str
            Best percentage tumor diameter change per patient (1D array,
            ``{patient_id: pct}`` mapping, DataFrame, or column name in ``data``).
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.waterfall` (such as
            ``patient_ids``, ``categories``, ``data``, ``recist_lines``,
            ``pd_threshold``, ``pr_threshold``, ``colors``, and axes formatting).

        Returns
        -------
        WaterfallResult
            TypedDict summarizing ``sorted_indices``, RECIST counts, ``orr_pct``,
            and ``dcr_pct``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(10)
        >>> pct = np.clip(rng.normal(-16.0, 40.0, size=20), -100.0, 90.0)
        >>> pids = [f"PT-{i + 1:02d}" for i in range(20)]
        >>> fig, ax = plt.subplots(figsize=(6.6, 3.4))
        >>> res = ax.waterfall(
        ...     pct,
        ...     patient_ids=pids,
        ...     title="RECIST Best Target Lesion Response",
        ...     ylabel=r"Tumor change ($\Delta D$, %)",
        ... )
        >>> fig.save("ax_waterfall.svg")
        """
        from .bio import clinical as _clinical

        return _clinical.waterfall(self, changes, **kwargs)

    def swimmer(self, durations: Any, **kwargs: Any) -> Any:
        """Plot a clinical patient-trajectory swimmer plot.

        Delegates to :func:`plotato.bio.swimmer` targeting this axes, drawing
        cohort-colored treatment duration bars, milestone event markers, and
        ongoing-therapy continuation arrows.

        Parameters
        ----------
        durations : array-like, sequence of SwimmerPatientDict, Mapping, DataFrame, or str
            Patient treatment durations (1D numeric array, list of patient dicts,
            ``{patient_id: duration}`` mapping, DataFrame, or column name in ``data``).
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.swimmer` (such as
            ``patient_ids``, ``events``, ``ongoing``, ``categories``, ``data``,
            ``time_unit``, ``colors``, and axes formatting).

        Returns
        -------
        SwimmerResult
            TypedDict containing ``sorted_indices``, ``cohorts``,
            ``ongoing_count``, and ``max_end_time``.

        Examples
        --------
        >>> import plotato as plt
        >>> records = [
        ...     {"patient_id": "PT-01", "duration": 20.5, "cohort": "Combo", "ongoing": True, "events": [(3.5, "PR"), (8.5, "CR")]},
        ...     {"patient_id": "PT-02", "duration": 14.0, "cohort": "Combo", "ongoing": True, "events": [(4.0, "PR")]},
        ...     {"patient_id": "PT-03", "duration": 10.5, "cohort": "Mono", "ongoing": False, "events": [(8.0, "PD")]},
        ...     {"patient_id": "PT-04", "duration": 16.5, "cohort": "Mono", "ongoing": True, "events": [(5.0, "PR")]},
        ... ]
        >>> fig, ax = plt.subplots(figsize=(6.4, 3.4))
        >>> ax.swimmer(records, time_unit="months", title="Treatment Duration Swimmer Plot", xlabel="Time ($t$, months)")
        >>> fig.save("ax_swimmer.svg")
        """
        from .bio import clinical as _clinical

        return _clinical.swimmer(self, durations, **kwargs)

    def oncoprint(self, alterations: Any, **kwargs: Any) -> Any:
        """Plot a multi-layer genomic alteration OncoPrint matrix.

        Delegates to :func:`plotato.bio.oncoprint` targeting this axes, plotting
        layered copy-number and mutation glyphs with frequency sorting and
        mutual-exclusivity (memo) sample ordering.

        Parameters
        ----------
        alterations : 2D sequence, 2D ndarray, Mapping, or DataFrame
            Gene-by-sample alteration matrix where cells contain ``None``,
            alteration strings (``'missense'``, ``'truncating'``, ``'amp'``,
            ``'homdel'``), or lists of co-occurring alterations.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.oncoprint` (such as
            ``genes``, ``samples``, ``sort_genes_by_freq``, ``sort_samples_memo``,
            ``colors``, ``show_sample_labels``, and axes formatting).

        Returns
        -------
        OncoPrintResult
            TypedDict with ``gene_order``, ``sample_order``,
            ``gene_frequencies``, and ``altered_sample_fraction``.

        Examples
        --------
        >>> import plotato as plt
        >>> cohort = {
        ...     "TP53": ["missense", "truncating", ["missense", "homdel"], "missense", None, "truncating"],
        ...     "KRAS": ["missense", "missense", None, ["amp", "missense"], None, None],
        ...     "CDKN2A": ["homdel", None, "homdel", None, "truncating", None],
        ... }
        >>> fig, ax = plt.subplots(figsize=(6.8, 3.0))
        >>> ax.oncoprint(cohort, samples=[f"S{i + 1}" for i in range(6)], show_sample_labels=True, title="Driver Comutation")
        >>> fig.save("ax_oncoprint.svg")
        """
        from .bio import clinical as _clinical

        return _clinical.oncoprint(self, alterations, **kwargs)

    def ramachandran(self, phi: Any, psi: Any = None, **kwargs: Any) -> Any:
        r"""Plot protein backbone torsion angles on a Ramachandran plot.

        Delegates to :func:`plotato.bio.ramachandran` targeting this axes,
        plotting ``(phi, psi)`` angles against favored and allowed structural
        basins and classifying conformational outliers.

        Parameters
        ----------
        phi : array-like of float, 2D ndarray, DataFrame, or str
            Backbone :math:`\phi` torsion angles in degrees, a ``(N, 2)``
            ``(phi, psi)`` array, a DataFrame with ``phi``/``psi`` columns, or
            a column name in ``data``.
        psi : array-like of float, str, or None, optional
            Backbone :math:`\psi` torsion angles in degrees aligned with ``phi``
            (or column name in ``data``); optional when ``phi`` supplies both.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.ramachandran` (such
            as ``labels``, ``data``, ``show_regions``, ``highlight_outliers``,
            ``point_alpha``, and axes formatting).

        Returns
        -------
        RamachandranResult
            TypedDict containing favored/allowed/outlier counts, percentages,
            and per-residue ``classifications``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(8)
        >>> phi = np.concatenate([rng.normal(-63.0, 10.0, 40), rng.normal(-122.0, 15.0, 30), np.array([115.0])])
        >>> psi = np.concatenate([rng.normal(-42.0, 10.0, 40), rng.normal(135.0, 15.0, 30), np.array([-135.0])])
        >>> fig, ax = plt.subplots(figsize=(4.8, 4.8))
        >>> ax.ramachandran(
        ...     phi,
        ...     psi,
        ...     title="Backbone Torsion Geometry",
        ...     xlabel=r"Torsion angle ($\phi$, deg)",
        ...     ylabel=r"Torsion angle ($\psi$, deg)",
        ... )
        >>> fig.save("ax_ramachandran.svg")
        """
        from .bio import clinical as _clinical

        return _clinical.ramachandran(self, phi, psi=psi, **kwargs)

    def cytometry_gate(self, x: Any, y: Any, polygon: Any, **kwargs: Any) -> Any:
        """Plot flow cytometry events with a polygon gate and inside/outside statistics.

        Delegates to :func:`plotato.bio.cytometry_gate` targeting this axes,
        performing exact Rust point-in-polygon gating with optional Logicle
        biexponential scaling and scatter or hexbin density rendering.

        Parameters
        ----------
        x : array-like of float or str
            Horizontal channel measurements (length ``N``) or column name in ``data``.
        y : array-like of float or str
            Vertical channel measurements (length ``N``) or column name in ``data``.
        polygon : 2D ndarray, sequence of (x, y) pairs, Mapping, or DataFrame
            Gate polygon vertices as shape ``(K, 2)``, list of ``(x, y)`` pairs,
            ``{'x': ..., 'y': ...}`` dict, or 2-column DataFrame.
        **kwargs : Any
            Keyword arguments forwarded to :func:`plotato.bio.cytometry_gate`
            (such as ``data``, ``label``, ``logicle``, ``plot_mode``,
            ``show_counts``, and gate/event styling options).

        Returns
        -------
        CytometryGateResult
            TypedDict containing ``total_events``, ``gated_events``,
            ``gated_pct``, ``centroid``, and boolean ``inside_mask``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(29)
        >>> fsc = np.concatenate([rng.normal(240.0, 55.0, 300), rng.normal(520.0, 60.0, 400)])
        >>> ssc = np.concatenate([rng.normal(380.0, 70.0, 300), rng.normal(190.0, 38.0, 400)])
        >>> gate = [(380.0, 100.0), (670.0, 100.0), (670.0, 290.0), (380.0, 290.0)]
        >>> fig, ax = plt.subplots(figsize=(5.2, 4.2))
        >>> ax.cytometry_gate(
        ...     fsc,
        ...     ssc,
        ...     gate,
        ...     label="Lymphocytes",
        ...     show_counts=True,
        ...     xlabel="Forward scatter (FSC-A, a.u.)",
        ...     ylabel="Side scatter (SSC-A, a.u.)",
        ... )
        >>> fig.save("ax_cytometry_gate.svg")
        """
        from .bio import cytometry_circos as _cytometry_circos

        return _cytometry_circos.cytometry_gate(self, x, y, polygon, **kwargs)
