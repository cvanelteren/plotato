"""Bar, area, fill_between, stackplot, span, and pie Axes mixin facade."""

from __future__ import annotations

from ._axes_bars_grouped import _AxesBarsGroupedMixin
from ._axes_bars_core import _AxesBarsCoreMixin
from ._axes_bars_bar import _AxesBarsBarMixin
from ._axes_bars_fill import _AxesBarsFillMixin
from ._axes_bars_pie import _AxesBarsPieMixin
from ._axes_bars_spans import _AxesBarsSpansMixin


class _AxesBarsMixin(
    _AxesBarsGroupedMixin,
    _AxesBarsCoreMixin,
    _AxesBarsBarMixin,
    _AxesBarsFillMixin,
    _AxesBarsPieMixin,
    _AxesBarsSpansMixin,
):
    """Bar, area, fill_between, stackplot, span, and pie methods for Plotato Axes."""


__all__ = [
    "_AxesBarsMixin",
]
