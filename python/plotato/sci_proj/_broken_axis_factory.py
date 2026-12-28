"""Figure-level :func:`broken_axes` factory constructor."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from .._typing import ScaleLike

import numpy as np

from .._bridge import figure_bridge
from .._plotato import compute_segment_ratios_py
from .._typing import BackendName
from ..figure import AxesGrid, Figure, subplots
from ._broken_axis_grid import (
    _configure_broken_grid_with_options,
    _sync_python_axes_limits,
)
from ._broken_axis_segments import (
    SegmentInput,
    _normalize_ratios,
    _normalize_y_segments_top_to_bottom,
    _parse_segments,
    _resolve_slash_size,
)

if TYPE_CHECKING:
    from .broken_axis import BrokenAxes


def broken_axes(
    xlims: Sequence[SegmentInput] | np.ndarray | None = None,
    ylims: Sequence[SegmentInput] | np.ndarray | None = None,
    *,
    wspace: float | str = 0.05,
    hspace: float | str = 0.05,
    d: float | None = 0.015,
    diag_size: float | None = None,
    tilt: float | None = None,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    despine: bool | None = None,
    figsize: tuple[float | str, float | str] | None = None,
    size_in: tuple[float | str, float | str] | None = None,
    refwidth: float | str | None = None,
    refheight: float | str | None = None,
    refaspect: float | None = None,
    journal: str | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: BackendName | str | None = None,
    fig: Figure | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    suptitle: str | None = None,
    grid: bool | None = None,
    xscale: ScaleLike | None = None,
    yscale: ScaleLike | None = None,
    apply_ratios: bool = True,
    **subplot_kw: object,
) -> BrokenAxes:
    """Create a broken or split-scale axes grid with automatic break markers.

    Constructs a synchronized grid of Plotato sub-axes for discontinuous X
    intervals, Y intervals, or both, hides interior spines/ticks, draws
    diagonal break slashes across each gap, and returns a :class:`BrokenAxes`
    wrapper supporting ``plot``, ``scatter``, ``fill_between``, ``format``,
    ``legend``, and ``colorbar``.

    Parameters
    ----------
    xlims : sequence of segment specs, ndarray, or None, optional
        Ordered horizontal axis intervals (left to right). Each segment may be
        an :class:`AxisSegment`, a ``(lo, hi)`` or ``(lo, hi, weight)`` tuple
        (numeric or datetime), or a dict with keys ``'lo'``/``'hi'`` and
        optional ``'weight'``. At least one of ``xlims`` or ``ylims`` must be
        supplied.
    ylims : sequence of segment specs, ndarray, or None, optional
        Vertical axis intervals (ascending or descending; automatically ordered
        top-to-bottom on the figure). Accepts the same segment formats as
        ``xlims``.
    wspace : float or str, default 0.05
        Horizontal gap between adjacent broken X panels (numeric inches or
        Plotato unit string such as ``'0.08in'``).
    hspace : float or str, default 0.05
        Vertical gap between adjacent broken Y panels.
    d : float or None, default 0.015
        Normalized size of diagonal break-slash marks drawn across split
        spines. Set to ``0`` or ``None`` to suppress diagonal slashes.
    diag_size : float or None, optional
        Explicit alias overriding ``d`` when provided.
    tilt : float or None, optional
        Diagonal break-slash angle in degrees (default uses Plotato's crisp
        45-degree slant).
    width_ratios : sequence of float or None, optional
        Explicit relative column widths matching ``len(xlims)``. Overrides
        data-span proportional ratios when supplied.
    height_ratios : sequence of float or None, optional
        Explicit relative row heights matching ``len(ylims)`` (top to bottom).
    despine : bool or None, optional
        Whether to hide top and right outer spines (``True``) or keep a full
        outer box frame (``False``). Defaults to the active Plotato theme.
    figsize : tuple of (float or str, float or str) or None, optional
        Explicit figure ``(width, height)`` in inches or unit strings.
    size_in : tuple of (float or str, float or str) or None, optional
        Alias for ``figsize`` in inches.
    refwidth : float, str, or None, optional
        Target reference width of the subplot grid (e.g. ``4.6`` inches).
    refheight : float, str, or None, optional
        Target reference height of the subplot grid.
    refaspect : float or None, optional
        Reference aspect ratio ``width / height`` for the overall grid.
    journal : str or None, optional
        Optional journal column preset (e.g. ``'nature'``, ``'science'``,
        ``'ieee'``) sizing the figure automatically.
    dpi : float or None, optional
        Figure raster resolution in dots per inch.
    theme : str or None, optional
        Optional Plotato theme name applied to the created figure.
    backend : BackendName, str, or None, optional
        Rendering backend override (e.g. ``'cpu'``, ``'auto'``).
    fig : Figure or None, optional
        Optional existing Plotato :class:`Figure` in which to create the broken
        axes grid.
    xlabel : str or None, optional
        Shared bottom x-axis label.
    ylabel : str or None, optional
        Shared left y-axis label.
    title : str or None, optional
        Figure title placed above the broken-axis grid.
    suptitle : str or None, optional
        Explicit super-title placed above the figure (takes precedence over
        ``title``).
    grid : bool or None, optional
        Whether to enable major gridlines across all panels.
    xscale : str, dict, or None, optional
        Axis scale applied to X panels (e.g. ``'linear'``, ``'log'``).
    yscale : str, dict, or None, optional
        Axis scale applied to Y panels (e.g. ``'linear'``, ``'log'``).
    apply_ratios : bool, default True
        When ``True``, size broken panels proportionally to each segment's
        span (or explicit segment ``weight``). Set ``False`` for equal-sized
        panels.
    **subplot_kw : Any
        Additional keyword arguments forwarded to ``plt.subplots()`` when
        constructing the underlying figure grid.

    Returns
    -------
    BrokenAxes
        Configured :class:`BrokenAxes` container managing the figure and
        sub-axes grid.

    Raises
    ------
    ValueError
        If both ``xlims`` and ``ylims`` are ``None`` or if segment bounds are
        invalid.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import broken_axes
    >>> t = np.concatenate([np.linspace(0.0, 12.0, 60), np.linspace(120.0, 140.0, 60)])
    >>> conc = np.where(t < 20.0, 10.0 * np.exp(-0.22 * t), 0.35 + 0.4 * np.exp(-0.15 * (t - 120.0)))
    >>> bax = broken_axes(
    ...     xlims=[(0.0, 12.0), (120.0, 140.0)],
    ...     refwidth=4.8,
    ...     xlabel="Time ($t$, min)",
    ...     ylabel="Concentration ($C$, mM)",
    ...     title="Biphasic Drug Clearance with Gap Break",
    ... )
    >>> bax.plot(t, conc, color="#0f766e", linewidth=1.8, label="Plasma level")
    >>> bax.legend(loc="ur")
    >>> bax.save("broken_axes_clearance.svg")
    """
    x_segs, x_dt = _parse_segments(xlims, name="xlims")
    raw_y_segs, y_dt = _parse_segments(ylims, name="ylims")
    y_segs = _normalize_y_segments_top_to_bottom(raw_y_segs)
    if x_segs is None and y_segs is None:
        raise ValueError("broken_axes() requires at least one of 'xlims' or 'ylims'")

    slash_d = _resolve_slash_size(d, diag_size)
    if tilt is not None:
        if isinstance(tilt, bool) or not math.isfinite(float(tilt)):
            raise ValueError(f"tilt must be a finite float in degrees, got {tilt!r}")
        tilt = float(tilt)

    nrows = len(y_segs) if y_segs is not None else 1
    ncols = len(x_segs) if x_segs is not None else 1
    x_tuples = [s.to_rust_tuple() for s in x_segs] if x_segs is not None else None
    y_tuples = [s.to_rust_tuple() for s in y_segs] if y_segs is not None else None

    eff_x_ratios = (
        _normalize_ratios(width_ratios, ncols, name="width_ratios")
        if width_ratios is not None
        else (
            list(compute_segment_ratios_py(x_tuples))
            if (apply_ratios and x_tuples is not None)
            else None
        )
    )
    eff_y_ratios = (
        _normalize_ratios(height_ratios, nrows, name="height_ratios")
        if height_ratios is not None
        else (
            list(compute_segment_ratios_py(y_tuples))
            if (apply_ratios and y_tuples is not None)
            else None
        )
    )

    both = x_segs is not None and y_segs is not None
    sp_kwargs = {
        k: v
        for k, v in {
            "squeeze": False,
            "wspace": wspace,
            "hspace": hspace,
            "width_ratios": eff_x_ratios,
            "height_ratios": eff_y_ratios,
            "sharex": subplot_kw.pop("sharex", "col" if both else True),
            "sharey": subplot_kw.pop("sharey", "row" if both else True),
            "spanx": subplot_kw.pop("spanx", True),
            "spany": subplot_kw.pop("spany", True),
            "figsize": figsize,
            "size_in": size_in,
            "refwidth": refwidth,
            "refheight": refheight,
            "refaspect": refaspect,
            "journal": journal,
            "dpi": dpi,
            "theme": theme,
            "backend": backend,
            **subplot_kw,
        }.items()
        if v is not None
    }

    if fig is not None:
        axs, target_fig = fig.subplots(nrows, ncols, **sp_kwargs), fig
    else:
        target_fig, axs = subplots(nrows, ncols, **sp_kwargs)

    from .broken_axis import BrokenAxes

    assert isinstance(axs, AxesGrid)
    rust_apply_ratios = apply_ratios and width_ratios is None and height_ratios is None
    owned_slashes = _configure_broken_grid_with_options(
        figure_bridge(target_fig),
        axs,
        x_tuples,
        y_tuples,
        slash_d=slash_d,
        tilt=tilt,
        despine=despine,
        apply_ratios=rust_apply_ratios,
    )
    _sync_python_axes_limits(axs, x_segs, y_segs, x_dt=x_dt, y_dt=y_dt)

    bax = BrokenAxes(
        target_fig,
        axs,
        xlims=x_segs,
        ylims=y_segs,
        diagonal_slash_size=slash_d,
        tilt=tilt,
        owned_slashes=owned_slashes,
        x_ratios=eff_x_ratios,
        y_ratios=eff_y_ratios,
    )
    init_fmt: dict[str, Any] = {
        k: v
        for k, v in (
            ("xlabel", xlabel),
            ("ylabel", ylabel),
            ("title", title),
            ("suptitle", suptitle),
            ("grid", grid),
            ("xscale", xscale),
            ("yscale", yscale),
        )
        if v is not None
    }
    if init_fmt:
        bax.format(**init_fmt)
    return bax
