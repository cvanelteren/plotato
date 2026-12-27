"""Colorbar proxies and figure-level guide placement mixin facade for Plotato Figure."""

from __future__ import annotations

from ._figure_guides_proxies import (
    _ColorbarOutlineProxy,
    _ColorbarAxesProxy,
    _ColorbarProxy,
)
from ._figure_guides_queue import _FigureGuidesQueueMixin
from ._figure_guides_sync import _FigureGuidesSyncMixin
from ._figure_guides_layout import _FigureGuidesLayoutMixin
from ._figure_guides_colorbar import _FigureGuidesColorbarMixin
from ._figure_guides_legend import _FigureGuidesLegendMixin


class _FigureGuidesMixin(
    _FigureGuidesQueueMixin,
    _FigureGuidesSyncMixin,
    _FigureGuidesLayoutMixin,
    _FigureGuidesColorbarMixin,
    _FigureGuidesLegendMixin,
):
    """Figure-level colorbar, legend, and guide queue methods for Plotato Figure."""


__all__ = [
    "_ColorbarOutlineProxy",
    "_ColorbarAxesProxy",
    "_ColorbarProxy",
    "_FigureGuidesMixin",
]
