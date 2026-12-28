"""Geographic projection helpers and 2D contour/pcolormesh methods for Plotato Axes."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any, TYPE_CHECKING, cast

from ._typing import ArrayLike, ColorLike, ColorSequence, DataContainer, GuidePlacement
import numpy as np
from ._axes_helpers import Mappable, _coerce_single_color

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _AxesGeoBioContourMixin(_MixinBase):
    """Geographic projection helpers and 2D contour/pcolormesh methods for Plotato Axes."""

    def _is_geo_projection(self) -> bool:
        try:
            spec_doc = json.loads(self._handle.spec_meta_json())
            ax_d = self._find_ax_spec_in_doc(spec_doc, self._id)
            proj = ax_d.get("projection") if isinstance(ax_d, dict) else None
            return isinstance(proj, dict) and "Geo" in proj
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to read geo projection from spec_meta_json: %s", exc)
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
        except (
            AttributeError,
            IndexError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            _LOGGER.debug(
                "Failed to read geo projection bounds from spec_meta_json: %s", exc
            )
        return ("", None, None)

    def coastlines(
        self,
        resolution: str = "110m",
        *,
        cache_dir: Any = None,
        color: ColorLike | ColorSequence | None = None,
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
                return cast("Axes", self)
        self.format(coast=True)
        return cast("Axes", self)

    def transform_vectors(
        self,
        lon: ArrayLike,
        lat: ArrayLike,
        u: ArrayLike,
        v: ArrayLike,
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
        dataset: ArrayLike | DataContainer | None = None,
        cyclic_wrap: bool | None = None,
        coast: bool | None = None,
        title: str | None = None,
        autoformat: bool = True,
        colorbar: GuidePlacement | None = None,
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
                except (
                    AttributeError,
                    KeyError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as exc:
                    _LOGGER.debug(
                        "Failed to inspect existing axes title in spec_meta_json: %s",
                        exc,
                    )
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
        dataset: ArrayLike | DataContainer | None = None,
        cyclic_wrap: bool | None = None,
        coast: bool | None = None,
        title: str | None = None,
        autoformat: bool = True,
        colorbar: GuidePlacement | None = None,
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
        dataset: ArrayLike | DataContainer | None = None,
        cyclic_wrap: bool | None = None,
        coast: bool | None = None,
        title: str | None = None,
        autoformat: bool = True,
        colorbar: GuidePlacement | None = None,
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
        dataset: ArrayLike | DataContainer | None = None,
        cyclic_wrap: bool | None = None,
        coast: bool | None = None,
        title: str | None = None,
        autoformat: bool = True,
        colorbar: GuidePlacement | None = None,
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
