"""Statistical distribution, clinical, flow, and bioinformatics Axes mixin facade."""

from __future__ import annotations

from ._axes_stats_hist import _AxesStatsHistMixin
from ._axes_stats_dist import _AxesStatsDistMixin
from ._axes_stats_box import _AxesStatsBoxMixin
from ._axes_stats_raincloud import _AxesStatsRaincloudMixin
from ._axes_stats_clinical import _AxesStatsClinicalMixin
from ._axes_stats_ridgeline import _AxesStatsRidgelineMixin


class _AxesStatsMixin(
    _AxesStatsHistMixin,
    _AxesStatsDistMixin,
    _AxesStatsBoxMixin,
    _AxesStatsRaincloudMixin,
    _AxesStatsClinicalMixin,
    _AxesStatsRidgelineMixin,
):
    """Statistical, distribution, flow, network, and genomics plotting methods for Plotato Axes."""


__all__ = [
    "_AxesStatsMixin",
]
