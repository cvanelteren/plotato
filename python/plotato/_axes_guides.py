"""Shapes, text, annotations, insets, secondary axes, legends, and colorbars mixin facade."""

from __future__ import annotations

from ._axes_guides_shapes import _AxesGuidesShapesMixin
from ._axes_guides_text import _AxesGuidesTextMixin
from ._axes_guides_annotate import _AxesGuidesAnnotateMixin
from ._axes_guides_insets import _AxesGuidesInsetsMixin
from ._axes_guides_secondary import _AxesGuidesSecondaryMixin
from ._axes_guides_legend import _AxesGuidesLegendMixin
from ._axes_guides_colorbar import _AxesGuidesColorbarMixin


class _AxesGuidesMixin(
    _AxesGuidesShapesMixin,
    _AxesGuidesTextMixin,
    _AxesGuidesAnnotateMixin,
    _AxesGuidesInsetsMixin,
    _AxesGuidesSecondaryMixin,
    _AxesGuidesLegendMixin,
    _AxesGuidesColorbarMixin,
):
    """Shape patches, text, annotations, insets, secondary axes, legends, and colorbars for Plotato Axes."""


__all__ = [
    "_AxesGuidesMixin",
]
