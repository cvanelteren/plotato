"""Axes formatting, limits, scales, ticks, labels, spines, and clearing mixin facade."""

from __future__ import annotations

from ._axes_format_titles import _AxesFormatTitlesMixin
from ._axes_format_spines import _AxesFormatSpinesMixin
from ._axes_format_projection import _AxesFormatProjectionMixin
from ._axes_format_locators import _AxesFormatLocatorsMixin
from ._axes_format_format import _AxesFormatPublicMixin
from ._axes_format_execute import _AxesFormatExecuteMixin
from ._axes_format_setters import _AxesFormatSettersMixin
from ._axes_format_getters import _AxesFormatGettersMixin
from ._axes_format_ticks import _AxesFormatTicksMixin
from ._axes_helpers import _coerce_single_color


class _AxesFormatMixin(
    _AxesFormatTitlesMixin,
    _AxesFormatSpinesMixin,
    _AxesFormatProjectionMixin,
    _AxesFormatLocatorsMixin,
    _AxesFormatPublicMixin,
    _AxesFormatExecuteMixin,
    _AxesFormatSettersMixin,
    _AxesFormatGettersMixin,
    _AxesFormatTicksMixin,
):
    """Axes formatting, limits, scales, ticks, labels, spines, and clearing methods for Plotato Axes."""


__all__ = [
    "_AxesFormatMixin",
    "_coerce_single_color",
]
