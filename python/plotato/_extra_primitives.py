"""Matplotlib-parity primitives, annotations, and signal/spectral plot helpers for :mod:`plotato.extra_plots`."""

from __future__ import annotations

from ._extra_primitives_clabel import _NAMED_FONT_SIZES as _NAMED_FONT_SIZES
from ._extra_primitives_clabel import _coerce_fontsize_pt as _coerce_fontsize_pt
from ._extra_primitives_clabel import _contour_polylines as _contour_polylines
from ._extra_primitives_clabel import (
    _find_axes_series_in_json as _find_axes_series_in_json,
)
from ._extra_primitives_clabel import _format_bar_value as _format_bar_value
from ._extra_primitives_clabel import bar_label as bar_label
from ._extra_primitives_clabel import clabel as clabel
from ._extra_primitives_eventplot import axline as axline
from ._extra_primitives_eventplot import broken_barh as broken_barh
from ._extra_primitives_eventplot import eventplot as eventplot
from ._extra_primitives_eventplot import quiverkey as quiverkey
from ._extra_primitives_psd import _build_window as _build_window
from ._extra_primitives_psd import _welch_csd as _welch_csd
from ._extra_primitives_psd import cohere as cohere
from ._extra_primitives_psd import csd as csd
from ._extra_primitives_psd import psd as psd
from ._extra_primitives_psd import specgram as specgram
from ._extra_primitives_spectra import _corr_impl as _corr_impl
from ._extra_primitives_spectra import _spectrum_fft as _spectrum_fft
from ._extra_primitives_spectra import acorr as acorr
from ._extra_primitives_spectra import angle_spectrum as angle_spectrum
from ._extra_primitives_spectra import magnitude_spectrum as magnitude_spectrum
from ._extra_primitives_spectra import phase_spectrum as phase_spectrum
from ._extra_primitives_spectra import xcorr as xcorr
from ._extra_primitives_stairs import _circumcircle_contains as _circumcircle_contains
from ._extra_primitives_stairs import _delaunay_2d as _delaunay_2d
from ._extra_primitives_stairs import ecdf as ecdf
from ._extra_primitives_stairs import stairs as stairs
from ._extra_primitives_stairs import triplot as triplot
from ._extra_primitives_table import arrow as arrow
from ._extra_primitives_table import fill as fill
from ._extra_primitives_table import table as table
