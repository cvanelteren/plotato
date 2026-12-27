"""1D line, scatter, errorbar, stem, reference line, and spectral Axes mixin facade."""

from __future__ import annotations

from ._axes_1d_emit import _Axes1DEmitMixin
from ._axes_1d_parse import _Axes1DParseMixin
from ._axes_1d_emit2d import _Axes1DEmit2DMixin
from ._axes_1d_plot import _Axes1DPlotMixin
from ._axes_1d_scales import _Axes1DScalesMixin
from ._axes_1d_scatter_emit import _Axes1DScatterEmitMixin
from ._axes_1d_scatter_group import _Axes1DScatterGroupMixin
from ._axes_1d_scatter import _Axes1DScatterMixin
from ._axes_1d_errorbar import _Axes1DErrorbarMixin
from ._axes_1d_refs import _Axes1DRefsMixin
from ._axes_1d_spectra import _Axes1DSpectraMixin
from ._axes_helpers import _parse_mpl_fmt


class _Axes1DMixin(
    _Axes1DEmitMixin,
    _Axes1DParseMixin,
    _Axes1DEmit2DMixin,
    _Axes1DPlotMixin,
    _Axes1DScalesMixin,
    _Axes1DScatterEmitMixin,
    _Axes1DScatterGroupMixin,
    _Axes1DScatterMixin,
    _Axes1DErrorbarMixin,
    _Axes1DRefsMixin,
    _Axes1DSpectraMixin,
):
    """1D plotting, scatter, errorbar, stem, reference line, and streaming methods for Plotato Axes."""


__all__ = [
    "_Axes1DMixin",
    "_parse_mpl_fmt",
]
