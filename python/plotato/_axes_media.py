"""Public RGB/RGBA image, vector SVG, and scientific icon overlay mixins for Axes and Figure."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from ._axes_helpers import _ArtistHandle
    from ._typing import ColorLike, TransformLike
    from ._typing_protocols import _AxesMixinHost as _AxesBase
    from ._typing_protocols import _FigureMixinHost as _FigureBase
    from .axes import Axes
    from .figure import Figure
else:
    _AxesBase = object
    _FigureBase = object


class _AxesMediaMixin(_AxesBase):
    """High-level image, vector SVG, and icon overlay methods on :class:`Axes`."""

    def add_image(
        self,
        source: object,
        *,
        xy: Sequence[float] | None = None,
        extent: Sequence[float] | None = None,
        size: float | None = None,
        width: float | None = None,
        height: float | None = None,
        anchor: str = "center",
        transform: TransformLike | None = None,
        alpha: float = 1.0,
        rotation: float = 0.0,
        interpolation: str = "bilinear",
        origin: str = "upper",
        zorder: float | None = None,
        clip_on: bool = True,
        label: str | None = None,
    ) -> _ArtistHandle:
        """Place a raster RGB/RGBA image (path, encoded bytes, or array) on this axes.

        Supports either bounding-box placement via ``extent=(xmin, xmax, ymin, ymax)``
        or aspect-preserving point-sized placement via ``xy=(x, y)`` with ``size`` /
        ``width`` / ``height`` in typographic points. Renders identically across PNG
        (CPU and WGPU), PDF, SVG, Typst, and interactive HTML.

        Parameters
        ----------
        source : str, os.PathLike, bytes, or ndarray
            Path to a PNG/JPEG/WebP image file, raw encoded image bytes, or an
            ``(H, W, 3)`` RGB / ``(H, W, 4)`` RGBA NumPy array.
        xy : sequence of 2 float or None, optional
            Anchor position ``(x, y)`` in ``transform`` coordinates for point-sized
            placement (mutually exclusive with ``extent``).
        extent : sequence of 4 float or None, optional
            Bounding box ``(xmin, xmax, ymin, ymax)`` in ``transform`` coordinates
            (mutually exclusive with ``xy``).
        size : float or None, optional
            Maximum dimension in typographic points when placing with ``xy``
            (default ``48.0`` when neither ``width`` nor ``height`` is given).
        width : float or None, optional
            Explicit rendered width in typographic points (preserves aspect ratio
            if ``height`` is omitted).
        height : float or None, optional
            Explicit rendered height in typographic points (preserves aspect ratio
            if ``width`` is omitted).
        anchor : str, default 'center'
            Alignment point on the image box (``'center'``, ``'lower left'``,
            ``'upper right'``, ``'lower right'``, ``'upper left'``, etc.).
        transform : TransformLike or None, optional
            Coordinate transform interpreting ``xy`` or ``extent`` (default
            ``ax.transData``; also accepts ``ax.transAxes`` or ``fig.transFigure``).
        alpha : float, default 1.0
            Opacity multiplier in ``[0.0, 1.0]`` composited with per-pixel alpha.
        rotation : float, default 0.0
            Counter-clockwise rotation angle in degrees around the image center.
        interpolation : {'bilinear', 'nearest'}, default 'bilinear'
            Resampling filter used when scaling pixels.
        origin : {'upper', 'lower'}, default 'upper'
            Whether row ``0`` of the source image sits at the top (``'upper'``)
            or bottom (``'lower'``).
        zorder : float or None, optional
            Drawing order relative to other artists on the axes.
        clip_on : bool, default True
            Clip the rendered image to the axes plot box when ``True``.
        label : str or None, optional
            Optional artist label.

        Returns
        -------
        _ArtistHandle
            Artist handle referencing the attached image overlay.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> img = np.zeros((16, 16, 4), dtype=np.uint8)
        >>> img[:, :, 0] = 30
        >>> img[:, :, 2] = 180
        >>> img[:, :, 3] = 220
        >>> fig, ax = plt.subplots()
        >>> ax.plot([0.0, 4.0], [0.0, 4.0])
        >>> _ = ax.add_image(img, xy=(2.0, 2.0), width=36.0, alpha=0.85)
        >>> assert "<image" in fig.to_svg()
        """
        from ._media_overlays import _axes_add_image

        return _axes_add_image(
            cast("Axes", self),
            source,
            xy=xy,
            extent=extent,
            size=size,
            width=width,
            height=height,
            anchor=anchor,
            transform=transform,
            alpha=alpha,
            rotation=rotation,
            interpolation=interpolation,
            origin=origin,
            zorder=zorder,
            clip_on=clip_on,
            label=label,
        )

    def add_svg(
        self,
        source: str | os.PathLike[str],
        *,
        xy: Sequence[float] | None = None,
        extent: Sequence[float] | None = None,
        size: float | None = None,
        width: float | None = None,
        height: float | None = None,
        anchor: str = "center",
        color: ColorLike | None = None,
        alpha: float = 1.0,
        rotation: float = 0.0,
        transform: TransformLike | None = None,
        zorder: float | None = None,
        clip_on: bool = True,
        label: str | None = None,
    ) -> _ArtistHandle:
        """Place a sanitized true-vector SVG graphic on this axes.

        Parses and sanitizes inline SVG markup, an ``.svg`` file path, or a
        registered icon name into native vector paths. Emits true vector paths
        in PDF and SVG exports (never rasterized bitmaps) and crisp DPI-scaled
        vector output in PNG and interactive HTML.

        Parameters
        ----------
        source : str or os.PathLike
            Inline ``<svg>...</svg>`` markup, path to an ``.svg`` file, or a
            registered/built-in icon name (see :func:`plotato.list_icons`).
        xy : sequence of 2 float or None, optional
            Anchor position ``(x, y)`` in ``transform`` coordinates (mutually
            exclusive with ``extent``).
        extent : sequence of 4 float or None, optional
            Bounding box ``(xmin, xmax, ymin, ymax)`` in ``transform``
            coordinates (mutually exclusive with ``xy``).
        size : float or None, optional
            Maximum dimension in typographic points for anchored placement
            (default ``16.0`` when ``width`` and ``height`` are omitted).
        width : float or None, optional
            Explicit width in typographic points (preserves ``viewBox`` aspect
            ratio if ``height`` is omitted).
        height : float or None, optional
            Explicit height in typographic points (preserves ``viewBox`` aspect
            ratio if ``width`` is omitted).
        anchor : str, default 'center'
            Alignment point on the SVG box (``'center'``, ``'lower left'``,
            ``'upper right'``, etc.).
        color : ColorLike or None, optional
            Optional palette tint replacing ``currentColor`` and visible
            strokes/fills while preserving transparency and ``none`` paints.
        alpha : float, default 1.0
            Opacity multiplier in ``[0.0, 1.0]``.
        rotation : float, default 0.0
            Counter-clockwise rotation angle in degrees around the SVG center.
        transform : TransformLike or None, optional
            Coordinate transform interpreting ``xy`` or ``extent`` (default
            ``ax.transData``; also accepts ``ax.transAxes`` or ``fig.transFigure``).
        zorder : float or None, optional
            Drawing order relative to other artists on the axes.
        clip_on : bool, default True
            Clip the vector graphic to the axes plot box when ``True``.
        label : str or None, optional
            Optional artist label.

        Returns
        -------
        _ArtistHandle
            Artist handle referencing the attached vector SVG layer.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots()
        >>> ax.plot([0.0, 5.0], [0.0, 5.0])
        >>> _ = ax.add_svg("sun", xy=(0.88, 0.85), size=18.0, color="#c83e2b", transform=ax.transAxes)
        >>> assert "<path" in fig.to_svg()
        """
        from ._media_overlays import _axes_add_svg

        return _axes_add_svg(
            cast("Axes", self),
            source,
            xy=xy,
            extent=extent,
            size=size,
            width=width,
            height=height,
            anchor=anchor,
            color=color,
            alpha=alpha,
            rotation=rotation,
            transform=transform,
            zorder=zorder,
            clip_on=clip_on,
            label=label,
        )

    def add_icon(
        self,
        name: str,
        xy: Sequence[float] = (0.5, 0.5),
        *,
        size: float | None = 16.0,
        width: float | None = None,
        height: float | None = None,
        color: ColorLike | None = None,
        alpha: float = 1.0,
        rotation: float = 0.0,
        anchor: str = "center",
        transform: TransformLike | None = None,
        zorder: float | None = None,
        clip_on: bool = True,
        label: str | None = None,
    ) -> _ArtistHandle:
        """Place a named true-vector scientific icon from :mod:`plotato.icons` on this axes.

        Resolves ``name`` against runtime-registered icons, user ``.svg`` files
        in ``~/.config/plotato/icons/`` (or ``$PLOTATO_ICON_DIR``), and Plotato's
        built-in Apache-2.0 scientific icon registry.

        Parameters
        ----------
        name : str
            Registered, user-directory, or built-in icon name (for example
            ``'sun'``, ``'dna'``, ``'flask'``, ``'network'``, ``'wind_turbine'``).
        xy : sequence of 2 float, default (0.5, 0.5)
            Anchor coordinates ``(x, y)`` interpreted by ``transform``.
        size : float or None, default 16.0
            Maximum icon dimension in typographic points (ignored when ``width``
            or ``height`` is provided).
        width : float or None, optional
            Explicit rendered width in typographic points.
        height : float or None, optional
            Explicit rendered height in typographic points.
        color : ColorLike or None, optional
            Palette tint color applied to the icon strokes and fills.
        alpha : float, default 1.0
            Opacity multiplier in ``[0.0, 1.0]``.
        rotation : float, default 0.0
            Counter-clockwise rotation angle in degrees.
        anchor : str, default 'center'
            Alignment point on the icon bounding box.
        transform : TransformLike or None, optional
            Coordinate transform interpreting ``xy`` (default ``ax.transData``;
            also accepts ``ax.transAxes`` or ``fig.transFigure``).
        zorder : float or None, optional
            Drawing order relative to other artists.
        clip_on : bool, default True
            Clip the icon to the axes plot box when ``True``.
        label : str or None, optional
            Optional artist label.

        Returns
        -------
        _ArtistHandle
            Artist handle referencing the attached vector icon layer.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots()
        >>> ax.plot([0.0, 6.0], [1.0, 4.0])
        >>> _ = ax.add_icon("flask", xy=(0.15, 0.85), size=18.0, color="#1e4e79", transform=ax.transAxes)
        >>> assert "<path" in fig.to_svg()
        """
        from ._media_overlays import _axes_add_icon

        return _axes_add_icon(
            cast("Axes", self),
            name,
            xy=xy,
            size=size,
            width=width,
            height=height,
            color=color,
            alpha=alpha,
            rotation=rotation,
            anchor=anchor,
            transform=transform,
            zorder=zorder,
            clip_on=clip_on,
            label=label,
        )


class _FigureMediaMixin(_FigureBase):
    """Figure-level RGB/RGBA image, vector SVG, and icon overlay methods on :class:`Figure`."""

    def add_image(
        self,
        source: object,
        *,
        xy: Sequence[float] | None = None,
        extent: Sequence[float] | None = None,
        size: float | None = None,
        width: float | None = None,
        height: float | None = None,
        anchor: str = "center",
        transform: TransformLike | None = None,
        alpha: float = 1.0,
        rotation: float = 0.0,
        interpolation: str = "bilinear",
        origin: str = "upper",
        zorder: float | None = None,
        clip_on: bool = False,
        label: str | None = None,
    ) -> _ArtistHandle:
        """Place a raster RGB/RGBA image overlay in figure coordinates.

        Defaults to ``transform=fig.transFigure`` and ``clip_on=False`` so logos,
        watermarks, or inset imagery can be positioned anywhere across the figure
        canvas.

        Parameters
        ----------
        source : str, os.PathLike, bytes, or ndarray
            Path to a PNG/JPEG/WebP image file, raw encoded bytes, or an
            ``(H, W, 3)`` / ``(H, W, 4)`` NumPy array.
        xy : sequence of 2 float or None, optional
            Anchor position ``(x, y)`` in ``transform`` coordinates (default
            ``fig.transFigure``).
        extent : sequence of 4 float or None, optional
            Bounding box ``(xmin, xmax, ymin, ymax)`` in ``transform`` coordinates.
        size : float or None, optional
            Maximum dimension in typographic points for anchored placement.
        width : float or None, optional
            Explicit width in typographic points.
        height : float or None, optional
            Explicit height in typographic points.
        anchor : str, default 'center'
            Alignment point on the image box.
        transform : TransformLike or None, optional
            Coordinate transform (default ``fig.transFigure``).
        alpha : float, default 1.0
            Opacity multiplier in ``[0.0, 1.0]``.
        rotation : float, default 0.0
            Counter-clockwise rotation angle in degrees.
        interpolation : {'bilinear', 'nearest'}, default 'bilinear'
            Resampling filter for scaled pixels.
        origin : {'upper', 'lower'}, default 'upper'
            Row-0 placement (top or bottom edge).
        zorder : float or None, optional
            Drawing order on the figure overlay layer.
        clip_on : bool, default False
            Whether to clip the image to the figure overlay bounds.
        label : str or None, optional
            Optional artist label.

        Returns
        -------
        _ArtistHandle
            Artist handle referencing the figure-level image overlay.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> badge = np.full((12, 12, 4), [30, 78, 121, 200], dtype=np.uint8)
        >>> fig, ax = plt.subplots()
        >>> ax.plot([0.0, 5.0], [1.0, 3.0])
        >>> _ = fig.add_image(badge, xy=(0.94, 0.92), size=20.0, anchor="upper right")
        >>> assert "<image" in fig.to_svg()
        """
        from ._media_overlays import _figure_add_image

        return _figure_add_image(
            cast("Figure", self),
            source,
            xy=xy,
            extent=extent,
            size=size,
            width=width,
            height=height,
            anchor=anchor,
            transform=transform,
            alpha=alpha,
            rotation=rotation,
            interpolation=interpolation,
            origin=origin,
            zorder=zorder,
            clip_on=clip_on,
            label=label,
        )

    def add_svg(
        self,
        source: str | os.PathLike[str],
        *,
        xy: Sequence[float] | None = None,
        extent: Sequence[float] | None = None,
        size: float | None = None,
        width: float | None = None,
        height: float | None = None,
        anchor: str = "center",
        color: ColorLike | None = None,
        alpha: float = 1.0,
        rotation: float = 0.0,
        transform: TransformLike | None = None,
        zorder: float | None = None,
        clip_on: bool = False,
        label: str | None = None,
    ) -> _ArtistHandle:
        """Place a sanitized true-vector SVG graphic in figure coordinates.

        Defaults to ``transform=fig.transFigure`` and ``clip_on=False``, emitting
        true vector paths in SVG and PDF exports.

        Parameters
        ----------
        source : str or os.PathLike
            Inline ``<svg>...</svg>`` markup, path to an ``.svg`` file, or a
            registered/built-in icon name.
        xy : sequence of 2 float or None, optional
            Anchor position ``(x, y)`` in ``transform`` coordinates.
        extent : sequence of 4 float or None, optional
            Bounding box ``(xmin, xmax, ymin, ymax)`` in ``transform`` coordinates.
        size : float or None, optional
            Maximum dimension in typographic points (default ``16.0``).
        width : float or None, optional
            Explicit width in typographic points.
        height : float or None, optional
            Explicit height in typographic points.
        anchor : str, default 'center'
            Alignment point on the SVG box.
        color : ColorLike or None, optional
            Optional palette tint color.
        alpha : float, default 1.0
            Opacity multiplier in ``[0.0, 1.0]``.
        rotation : float, default 0.0
            Counter-clockwise rotation angle in degrees.
        transform : TransformLike or None, optional
            Coordinate transform (default ``fig.transFigure``).
        zorder : float or None, optional
            Drawing order on the figure overlay layer.
        clip_on : bool, default False
            Whether to clip the SVG graphic to the figure overlay bounds.
        label : str or None, optional
            Optional artist label.

        Returns
        -------
        _ArtistHandle
            Artist handle referencing the figure-level SVG layer.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots()
        >>> ax.plot([0.0, 5.0], [1.0, 3.0])
        >>> _ = fig.add_svg("compass", xy=(0.94, 0.92), size=18.0, color="#1e4e79")
        >>> assert "<path" in fig.to_svg()
        """
        from ._media_overlays import _figure_add_svg

        return _figure_add_svg(
            cast("Figure", self),
            source,
            xy=xy,
            extent=extent,
            size=size,
            width=width,
            height=height,
            anchor=anchor,
            color=color,
            alpha=alpha,
            rotation=rotation,
            transform=transform,
            zorder=zorder,
            clip_on=clip_on,
            label=label,
        )

    def add_icon(
        self,
        name: str,
        xy: Sequence[float] = (0.5, 0.5),
        *,
        size: float | None = 16.0,
        width: float | None = None,
        height: float | None = None,
        color: ColorLike | None = None,
        alpha: float = 1.0,
        rotation: float = 0.0,
        anchor: str = "center",
        transform: TransformLike | None = None,
        zorder: float | None = None,
        clip_on: bool = False,
        label: str | None = None,
    ) -> _ArtistHandle:
        """Place a named true-vector scientific icon in figure coordinates.

        Parameters
        ----------
        name : str
            Registered, user-directory, or built-in icon name.
        xy : sequence of 2 float, default (0.5, 0.5)
            Anchor position ``(x, y)`` in ``transform`` coordinates.
        size : float or None, default 16.0
            Maximum dimension in typographic points.
        width : float or None, optional
            Explicit width in typographic points.
        height : float or None, optional
            Explicit height in typographic points.
        color : ColorLike or None, optional
            Optional palette tint color.
        alpha : float, default 1.0
            Opacity multiplier in ``[0.0, 1.0]``.
        rotation : float, default 0.0
            Counter-clockwise rotation angle in degrees.
        anchor : str, default 'center'
            Alignment point on the icon box.
        transform : TransformLike or None, optional
            Coordinate transform (default ``fig.transFigure``).
        zorder : float or None, optional
            Drawing order on the figure overlay layer.
        clip_on : bool, default False
            Whether to clip the icon to the figure overlay bounds.
        label : str or None, optional
            Optional artist label.

        Returns
        -------
        _ArtistHandle
            Artist handle referencing the figure-level vector icon layer.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots()
        >>> ax.plot([0.0, 5.0], [1.0, 3.0])
        >>> _ = fig.add_icon("globe", xy=(0.94, 0.92), size=18.0, color="#8f3d5e")
        >>> assert "<path" in fig.to_svg()
        """
        from ._media_overlays import _figure_add_icon

        return _figure_add_icon(
            cast("Figure", self),
            name,
            xy=xy,
            size=size,
            width=width,
            height=height,
            color=color,
            alpha=alpha,
            rotation=rotation,
            anchor=anchor,
            transform=transform,
            zorder=zorder,
            clip_on=clip_on,
            label=label,
        )
