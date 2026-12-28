"""WCS coordinate helpers and stereonet/IPF projection methods for Plotato Axes."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING, cast
from .wcs import WcsCoordsProxy, WcsOverlayProxy, WcsTransform, _to_deg

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGeoBioWcsMixin(_MixinBase):
    """WCS coordinate helpers and stereonet/IPF projection methods for Plotato Axes."""

    @property
    def coords(self) -> WcsCoordsProxy:
        """Return the drop-in Astropy `WCSAxes.coords` proxy for this axes."""
        if self._coords_proxy is None:
            self._coords_proxy = WcsCoordsProxy(cast("Axes", self))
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
        if TYPE_CHECKING:
            self = cast("Axes", self)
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
        if TYPE_CHECKING:
            self = cast("Axes", self)
        return WcsOverlayProxy(self, overlay_idx, str(frame))

    def add_beam(
        self,
        major: object,
        minor: object,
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
        return cast("Axes", self)

    def add_scalebar(
        self,
        length: object,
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
        return cast("Axes", self)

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

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _stereonet.stereonet_grid(self, kind=kind, **kwargs)

    def stereonet_planes(
        self, strikes: object, dips: object = None, **kwargs: Any
    ) -> object:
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _stereonet.stereonet_planes(self, strikes, dips, **kwargs)

    def stereonet_poles(
        self,
        trends_or_strikes: object,
        plunges_or_dips: object = None,
        from_planes: bool = False,
        **kwargs: Any,
    ) -> object:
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _stereonet.stereonet_poles(
            self,
            trends_or_strikes,
            plunges_or_dips,
            from_planes=from_planes,
            **kwargs,
        )

    def stereonet_small_circle(
        self, trend: float, plunge: float, half_angle: float, **kwargs: Any
    ) -> object:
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _stereonet.stereonet_small_circle(
            self, trend, plunge, half_angle, **kwargs
        )

    def ipf_triangle(self, orientations: object = None, **kwargs: Any) -> object:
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

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _stereonet.ipf_triangle(self, orientations, **kwargs)
