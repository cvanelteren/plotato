"""Geographic, scientific projection, chemistry, and biology Axes mixin facade."""

from __future__ import annotations

from ._axes_geo_bio_contour import _AxesGeoBioContourMixin
from ._axes_geo_bio_choropleth import _AxesGeoBioChoroplethMixin
from ._axes_geo_bio_inset import _AxesGeoBioInsetMixin
from ._axes_geo_bio_raster import _AxesGeoBioRasterMixin
from ._axes_geo_bio_healpix import _AxesGeoBioHealpixMixin
from ._axes_geo_bio_hillshade import _AxesGeoBioHillshadeMixin
from ._axes_geo_bio_vectors import _AxesGeoBioVectorsMixin
from ._axes_geo_bio_basemap import _AxesGeoBioBasemapMixin
from ._axes_geo_bio_seismo import _AxesGeoBioSeismoMixin
from ._axes_geo_bio_wcs import _AxesGeoBioWcsMixin
from ._axes_geo_bio_sci import _AxesGeoBioSciMixin
from ._axes_geo_bio_chem import _AxesGeoBioChemMixin
from ._axes_geo_bio_bio import _AxesGeoBioBioMixin


class _AxesGeoBioMixin(
    _AxesGeoBioContourMixin,
    _AxesGeoBioChoroplethMixin,
    _AxesGeoBioInsetMixin,
    _AxesGeoBioRasterMixin,
    _AxesGeoBioHealpixMixin,
    _AxesGeoBioHillshadeMixin,
    _AxesGeoBioVectorsMixin,
    _AxesGeoBioBasemapMixin,
    _AxesGeoBioSeismoMixin,
    _AxesGeoBioWcsMixin,
    _AxesGeoBioSciMixin,
    _AxesGeoBioChemMixin,
    _AxesGeoBioBioMixin,
):
    """Geographic, WCS, scientific projection, chemistry, and biology methods for Plotato Axes."""


__all__ = [
    "_AxesGeoBioMixin",
]
