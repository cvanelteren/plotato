"""2D field, image, contour, vector, triangulation, and 3D Axes mixin facade."""

from __future__ import annotations

from ._axes_2d_style import _Axes2DStyleMixin
from ._axes_2d_imshow import _Axes2DImshowMixin
from ._axes_2d_pcolormesh import _Axes2DPcolormeshMixin
from ._axes_2d_contour import _Axes2DContourMixin
from ._axes_2d_contourf import _Axes2DContourfMixin
from ._axes_2d_quiver import _Axes2DQuiverMixin
from ._axes_2d_datashade import _Axes2DDatashadeMixin
from ._axes_2d_hexbin import _Axes2DHexbinMixin
from ._axes_2d_fields import _Axes2DFieldsMixin
from ._axes_2d_tri import _Axes2DTriMixin
from ._axes_2d_tricontourf import _Axes2DTricontourfMixin
from ._axes_2d_3d import _Axes2D3DMixin
from ._axes_media import _AxesMediaMixin
from ._layers3d import _AxesLayers3DMixin


class _Axes2DMixin(
    _Axes2DStyleMixin,
    _Axes2DImshowMixin,
    _Axes2DPcolormeshMixin,
    _Axes2DContourMixin,
    _Axes2DContourfMixin,
    _Axes2DQuiverMixin,
    _Axes2DDatashadeMixin,
    _Axes2DHexbinMixin,
    _Axes2DFieldsMixin,
    _Axes2DTriMixin,
    _Axes2DTricontourfMixin,
    _Axes2D3DMixin,
    _AxesLayers3DMixin,
    _AxesMediaMixin,
):
    """2D field, image, contour, vector, triangulation, and 3D plotting methods for Plotato Axes."""


__all__ = [
    "_Axes2DMixin",
]
