"""Terrain hillshade rendering method for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from ._typing import ArrayLike, ColormapLike, GuidePlacement, NormLike, TransformLike
import numpy as np
from ._axes_helpers import Mappable, _format_xarray_label

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGeoBioHillshadeMixin(_MixinBase):
    """Terrain hillshade rendering method for Plotato Axes."""

    def hillshade(
        self,
        elevation: ArrayLike,
        *,
        cmap: ColormapLike = "topo_hypsometric",
        azdeg: float = 315.0,
        altdeg: float = 45.0,
        multidirectional: bool = True,
        lights: Sequence[Sequence[float]] | None = None,
        lightsource: object = None,
        vert_exag: float = 1.0,
        dx: float = 1.0,
        dy: float = 1.0,
        blend_mode: str = "soft",
        fraction: float = 1.0,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: NormLike | None = None,
        extent: Sequence[float] | None = None,
        lon: ArrayLike | None = None,
        lat: ArrayLike | None = None,
        crs: TransformLike | None = None,
        affine: Sequence[float] | None = None,
        origin: str = "upper",
        interp: str = "bilinear",
        nodata: float | None = None,
        out_shape: tuple[int, int] = (256, 512),
        alpha: float = 1.0,
        colorbar: GuidePlacement = False,
        colorbar_kw: dict[str, object] | None = None,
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
            getattr(eff_norm, "to_plotato_spec")()
            if eff_norm is not None and hasattr(eff_norm, "to_plotato_spec")
            else eff_norm
        )
        eff_vmin = vmin
        eff_vmax = vmax
        if eff_norm is not None:
            norm_vmin = getattr(eff_norm, "vmin", None)
            if eff_vmin is None and norm_vmin is not None:
                eff_vmin = float(norm_vmin)
            norm_vmax = getattr(eff_norm, "vmax", None)
            if eff_vmax is None and norm_vmax is not None:
                eff_vmax = float(norm_vmax)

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
