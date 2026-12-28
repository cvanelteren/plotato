"""Seismology, stratigraphy, geodesic, and cartographic furniture methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike
from ._typing import ColorLike, ColorSequence
import numpy as np
from ._axes_helpers import _coerce_single_color
from ._typing import ScalebarUnits

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGeoBioSeismoMixin(_MixinBase):
    """Seismology, stratigraphy, geodesic, and cartographic furniture methods for Plotato Axes."""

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
    ) -> dict[str, object]:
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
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
        **kwargs: object,
    ) -> list[dict[str, object]]:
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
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
        beds: Sequence[Mapping[str, object]] | Any,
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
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
        color: ColorLike | ColorSequence | None = None,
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
        lons: ArrayLike,
        lats: ArrayLike,
        *,
        radius_km: float = 500.0,
        color: ColorLike | ColorSequence | None = None,
        edgecolor: ColorLike | ColorSequence | None = None,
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
        color: ColorLike | ColorSequence | None = None,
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
        return cast("Axes", self)

    def geo_scalebar(
        self,
        *,
        x: float = 0.08,
        y: float = 0.08,
        length: float | None = None,
        units: ScalebarUnits | str = "km",
        color: ColorLike | ColorSequence | None = None,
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
