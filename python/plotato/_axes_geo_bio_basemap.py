"""Basemap overlays, stippling, and meteorology section methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import (
    ArrayLike,
    ColormapLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LevelsLike,
    NormLike,
)
from ._axes_helpers import Mappable

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGeoBioBasemapMixin(_MixinBase):
    """Basemap overlays, stippling, and meteorology section methods for Plotato Axes."""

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
        attribution_kw: Mapping[str, object] | None = None,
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
        attribution_kw : Mapping[str, object], optional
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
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
        *args: object,
        mask: object = None,
        pvalues: ArrayLike | None = None,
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
        **kwargs: object,
    ) -> dict[str, object]:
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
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
        x: DataKeyOrArray,
        pressure_hpa: object = None,
        data: DataContainer | None = None,
        *,
        kind: str = "contourf",
        cmap: ColormapLike | None = None,
        levels: LevelsLike | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: NormLike | None = None,
        contours: object = None,
        contour_levels: int | Sequence[float] = 8,
        contour_color: str = "#111111",
        contour_linewidth: float = 0.8,
        contour_labels: bool = False,
        u: DataKeyOrArray | None = None,
        w: DataKeyOrArray | None = None,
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
        colorbar: GuidePlacement = "b",
        colorbar_kw: Mapping[str, object] | None = None,
        **kwargs: object,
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
        colorbar_kw : Mapping[str, object], optional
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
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
        x: DataKeyOrArray,
        time: object = None,
        data: DataContainer | None = None,
        *,
        orientation: str = "vertical",
        kind: str = "contourf",
        cmap: ColormapLike | None = None,
        levels: LevelsLike | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        diverging: bool | None = None,
        norm: NormLike | None = None,
        contours: object = None,
        contour_levels: int | Sequence[float] = 6,
        contour_color: str = "#111111",
        contour_linewidth: float = 0.75,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        colorbar: GuidePlacement = "r",
        colorbar_kw: Mapping[str, object] | None = None,
        **kwargs: object,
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
        colorbar_kw : Mapping[str, object], optional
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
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
        lon: ArrayLike,
        lat: ArrayLike,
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
        **kwargs: object,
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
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
