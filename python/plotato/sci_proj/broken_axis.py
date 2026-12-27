"""Broken and split-scale axes wrapper for Plotato.

Provides :func:`broken_axes` and :class:`BrokenAxes`, wrapping Plotato's
pure-Rust multi-segment broken-axis engine (``configure_broken_axes``,
``split_xy_segments``, and ``compute_segment_ratios_py``) with automatic
data splitting, synchronized color cycling, and deduplicated legends.
"""

from __future__ import annotations

from ._broken_axis_embedded import (
    broken_axes_in_axes,
)
from ._broken_axis_factory import broken_axes
from ._broken_axis_plot import _BrokenAxesPlotMixin
from ._broken_axis_segments import (
    AxisSegment,
)


class BrokenAxes(_BrokenAxesPlotMixin):
    """Wrapper around a grid of Plotato ``Axes`` representing broken X and/or Y axes.

    Parameters
    ----------
    fig : Figure
        Parent Plotato ``Figure`` hosting the broken-axis sub-axes grid.
    axs : AxesGrid
        2D ``AxesGrid`` of child sub-axes corresponding to each contiguous
        ``(xlim, ylim)`` data interval cell.
    xlims : sequence of AxisSegment or None, optional
        Ordered horizontal ``AxisSegment`` intervals along the broken X axis,
        or ``None`` when only the Y axis is broken.
    ylims : sequence of AxisSegment or None, optional
        Ordered vertical ``AxisSegment`` intervals along the broken Y axis,
        or ``None`` when only the X axis is broken.
    diagonal_slash_size : float, default 0.015
        Size of diagonal break-slash marks expressed as a fraction of child
        axes dimensions (``0.0`` suppresses break marks).
    tilt : float or None, optional
        Optional inclination angle in degrees for the diagonal break-slash
        marks.
    owned_slashes : Mapping[int, Sequence[dict]] or None, optional
        Mapping from child axes IDs to their owned break-slash annotation specs.
    host_ax : Axes or None, optional
        Original host ``Axes`` slot subdivided when created via
        ``ax.broken_axis(...)``, or ``None`` for figure-level broken axes.
    x_ratios : sequence of float or None, optional
        Relative horizontal span weights across child columns.
    y_ratios : sequence of float or None, optional
        Relative vertical span weights across child rows.
    col_widths : sequence of float or None, optional
        Effective column width weights applied to the layout grid.
    row_heights : sequence of float or None, optional
        Effective row height weights applied to the layout grid.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import broken_axes
    >>> x = np.concatenate([np.linspace(0.0, 4.0, 25), np.linspace(96.0, 100.0, 25)])
    >>> y = np.sin(x) + 0.015 * x
    >>> bax = broken_axes(xlims=[(0.0, 4.5), (95.5, 100.0)], xlabel="Time ($t$)", ylabel="Signal ($y$)")
    >>> bax.plot(x, y, color="#2563eb")
    >>> assert "<svg" in bax.fig.to_svg()
    """


__all__ = [
    "AxisSegment",
    "BrokenAxes",
    "broken_axes",
    "broken_axes_in_axes",
]
