"""Geographic raster and geo_imshow methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from ._typing import (
    ArrayLike,
    ColormapLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    TransformLike,
)
import numpy as np
from ._axes_helpers import Mappable, _format_xarray_label

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGeoBioRasterMixin(_MixinBase):
    """Geographic raster and geo_imshow methods for Plotato Axes."""

    def geo_raster(
        self,
        data: ArrayLike | DataContainer,
        *,
        extent: Sequence[float] | None = None,
        lon: DataKeyOrArray | None = None,
        lat: DataKeyOrArray | None = None,
        crs: TransformLike | None = None,
        affine: Sequence[float] | None = None,
        cmap: ColormapLike = "Viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        interp: str = "bilinear",
        nodata: float | None = None,
        out_shape: tuple[int, int] = (256, 512),
        alpha: float = 1.0,
        colorbar: GuidePlacement = False,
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
        data: ArrayLike | DataContainer,
        *,
        extent: Sequence[float] | None = None,
        lon: DataKeyOrArray | None = None,
        lat: DataKeyOrArray | None = None,
        crs: TransformLike | None = None,
        affine: Sequence[float] | None = None,
        origin: str = "upper",
        cmap: ColormapLike = "Viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        interpolation: str = "bilinear",
        interp: str | None = None,
        nodata: float | None = None,
        out_shape: tuple[int, int] = (256, 512),
        alpha: float = 1.0,
        colorbar: GuidePlacement = False,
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
