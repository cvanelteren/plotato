"""2D histogram, KDE, radar, and Taylor correlation plotting helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    DataContainer,
    LevelsLike,
    NormLike,
    SizeLike,
)

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._plot_types_area import area, areax
from ._plot_types_parametric import _build_colorbar_kw, _resolve_color_mapping
from ._plot_types_raincloud import _gaussian_kde
from .colors import Colormap, Cycle
from .rc import rc


def hist2d(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    bins: int | tuple[int, int] | Sequence[Any] = 25,
    *,
    range: Any = None,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    density: bool = False,
    cbar: bool = False,
    colorbar: bool | str | None = None,
    alpha: float = 1.0,
    norm: NormLike | None = None,
    levels: LevelsLike | None = None,
    discrete: bool | None = None,
    robust: bool | float | Sequence[float] = False,
    symmetric: bool = False,
    vcenter: float | None = None,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> Any:
    r"""Plot a 2D bivariate histogram using ``numpy.histogram2d`` and ``pcolormesh``.

    Bins finite ``(x, y)`` observations into a 2D rectangular grid and renders
    the resulting counts (or probability density) as a color-mapped quad mesh.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the 2D histogram.
    x : array-like
        1D array of x-coordinates (flattened internally; non-finite pairs are
        dropped).
    y : array-like
        1D array of y-coordinates matching the length of ``x``.
    bins : int, tuple of (int, int), or sequence of array-like, default 25
        Bin specification forwarded to ``numpy.histogram2d``: a single integer
        for both axes, ``(nx, ny)``, or explicit ``[xedges, yedges]`` arrays.
    range : sequence of (float, float) or None, optional
        Explicit ``[[xmin, xmax], [ymin, ymax]]`` histogram bounds forwarded
        to ``numpy.histogram2d``. Defaults to data min/max.
    cmap : str or Colormap or None, optional
        Colormap name or :class:`~plotato.colors.Colormap` instance.
    vmin : float or None, optional
        Lower bound of the color scale.
    vmax : float or None, optional
        Upper bound of the color scale.
    density : bool, default False
        If ``True``, normalize bin values so the 2D integral equals ``1.0``
        instead of raw counts.
    cbar : bool, default False
        If ``True``, attach a colorbar for the binned density/counts.
    colorbar : bool, str, or None, optional
        Overrides ``cbar`` when provided; accepts ``True`` or a colorbar
        location string such as ``'r'`` or ``'b'``.
    alpha : float, default 1.0
        Opacity of the histogram mesh in ``[0, 1]``.
    norm : Normalize, str, or None, optional
        Color normalizer instance or name (e.g. ``LogNorm()`` or ``'log'``)
        for wide dynamic-range counts.
    levels : int or sequence of float, optional
        Discrete color level count or explicit monotonic bin edges.
    discrete : bool or None, optional
        Whether to discretize colormap lookup into distinct bands.
    robust : bool, float, or sequence of float, default False
        Compute ``vmin``/``vmax`` from robust percentiles instead of raw
        min/max.
    symmetric : bool, default False
        Center the color scale symmetrically around ``0`` or ``vcenter``.
    vcenter : float or None, optional
        Diverging center value for two-slope normalization.
    colorbar_kw : mapping of str to Any, optional
        Extra keyword arguments forwarded to ``ax.colorbar()``.

    Returns
    -------
    Mappable
        Color-mapping handle for the rendered 2D histogram mesh.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(19)
    >>> x = rng.normal(0.0, 1.0, size=2500)
    >>> y = 0.65 * x + rng.normal(0.0, 0.75, size=2500)
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.2)
    >>> plt.plot_types.hist2d(
    ...     ax, x, y, bins=(30, 30), cmap="magma", colorbar="r",
    ...     colorbar_kw={"label": "Bin count ($N$)"},
    ... )
    >>> ax.format(xlabel="PC 1 ($z_1$)", ylabel="PC 2 ($z_2$)", title="Bivariate Density")
    >>> fig.save("hist2d_bivariate.svg")
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    counts, xedges, yedges = np.histogram2d(
        x_arr[mask], y_arr[mask], bins=bins, range=range, density=bool(density)
    )
    cm, eff_vmin, eff_vmax, eff_norm, ax_norm, resolved_levels = _resolve_color_mapping(
        counts,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        levels=levels,
        discrete=discrete,
        robust=robust,
        symmetric=symmetric,
        vcenter=vcenter,
    )
    mappable = ax.pcolormesh(
        xedges,
        yedges,
        counts.T,
        cmap=cm,
        vmin=eff_vmin,
        vmax=eff_vmax,
        norm=ax_norm,
        alpha=float(alpha),
    )
    mappable.levels = resolved_levels
    mappable.norm = eff_norm
    eff_cbar = bool(colorbar) if colorbar is not None else bool(cbar)
    if eff_cbar:
        cb_kw = _build_colorbar_kw(
            colorbar_kw,
            levels=resolved_levels,
            discrete=discrete,
            norm=ax_norm,
        )
        if isinstance(colorbar, str) and "loc" not in cb_kw and "side" not in cb_kw:
            cb_kw["loc"] = colorbar
        ax.colorbar(mappable, **cb_kw)
    return mappable


def kde(
    ax: Axes,
    data: ArrayLike | DataContainer,
    *,
    gridsize: int = 200,
    bandwidth: float | None = None,
    color: str | None = None,
    linewidth: float = 1.6,
    fill: bool = True,
    alpha: float = 0.25,
    label: str | None = None,
    horizontal: bool = False,
    rug: bool = False,
) -> Any:
    r"""Plot a 1D Gaussian kernel density estimate curve with optional fill and rug marks.

    Evaluates a pure-NumPy Gaussian KDE over a padded uniform grid spanning
    the finite data support using Silverman's rule of thumb when ``bandwidth``
    is omitted.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the density curve.
    data : array-like
        1D (or flattenable) numeric sample values. Non-finite entries are
        ignored; raises ``ValueError`` if no finite values remain.
    gridsize : int, default 200
        Number of evaluation points along the padded density grid.
    bandwidth : float or None, optional
        Gaussian kernel standard deviation in data units. Uses Silverman's
        bandwidth rule when ``None``.
    color : str or None, optional
        Line and fill color string. Defaults to the first color in the active
        ``rc["cycle"]``.
    linewidth : float, default 1.6
        Stroke width in points for the density curve outline.
    fill : bool, default True
        Whether to shade the area underneath the density curve to zero.
    alpha : float, default 0.25
        Opacity of the shaded area under the curve in ``[0, 1]``.
    label : str or None, optional
        Legend label attached to the density curve.
    horizontal : bool, default False
        If ``True``, plot density along the x-axis and data values along the
        y-axis.
    rug : bool, default False
        If ``True``, draw small sample markers near the zero baseline showing
        individual observation positions.

    Returns
    -------
    Axes
        The target axes containing the rendered KDE curve.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(23)
    >>> bimodal = np.concatenate([rng.normal(-1.4, 0.55, 180), rng.normal(1.6, 0.7, 220)])
    >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.6)
    >>> plt.plot_types.kde(ax, bimodal, color="#0f766e", fill=True, rug=True, label="Mixture")
    >>> ax.format(xlabel="Log-intensity ($x$)", ylabel="Density ($p(x)$)")
    >>> ax.legend(loc="ur")
    >>> fig.save("kde_bimodal.svg")
    """
    vals = np.asarray(data, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError("kde() requires at least one finite value")
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    pad = 0.15 * max(1e-6, vmax - vmin)
    grid = np.linspace(vmin - pad, vmax + pad, int(gridsize))
    dens = _gaussian_kde(vals, grid, bandwidth=bandwidth)
    col = color if color is not None else Cycle(rc["cycle"]).color_at(0)

    if horizontal:
        if fill:
            areax(ax, grid, dens, 0.0, color=col, alpha=alpha, line=False)
        ax.plot(dens, grid, color=col, linewidth=float(linewidth), label=label)
        if rug:
            rug_x = float(np.max(dens)) * 0.04 if dens.size > 0 else 0.01
            ax.scatter(
                np.full_like(vals, rug_x * 0.5), vals, s=6.0, color=col, alpha=0.6
            )
    else:
        if fill:
            area(ax, grid, dens, 0.0, color=col, alpha=alpha, line=False)
        ax.plot(grid, dens, color=col, linewidth=float(linewidth), label=label)
        if rug:
            rug_y = float(np.max(dens)) * 0.04 if dens.size > 0 else 0.01
            ax.scatter(
                vals, np.full_like(vals, rug_y * 0.5), s=6.0, color=col, alpha=0.6
            )
    return ax


def radar(
    ax: Axes,
    values: Sequence[float] | np.ndarray | Mapping[str, Sequence[float]],
    labels: Sequence[str] | None = None,
    **kwargs: Any,
) -> Any:
    r"""Draw a multi-variable radar (spider) chart using Plotato's native engine.

    Convenience wrapper forwarding to :func:`plotato.extra_plots.radar` for
    plotting one or more multivariate profiles around shared radial spokes.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the radar chart.
    values : 1D array-like, 2D array-like, or mapping of str to sequence of float
        Profile values across at least 3 variables. Accepts a 1D vector of
        length ``M``, a 2D array of shape ``(n_series, M)``, or a mapping
        ``{series_name: values}``.
    labels : sequence of str or None, optional
        Spoke labels for each of the ``M`` variables around the perimeter.
    **kwargs : Any
        Additional keyword options forwarded to
        :func:`plotato.extra_plots.radar`, including ``colors``, ``fill``,
        ``fill_alpha``, ``vmax``, ``r_lim``, ``n_rings``, ``circular``,
        ``start_angle_deg``, ``fontsize``, and ``legend``.

    Returns
    -------
    Axes
        The target axes containing the rendered radar chart.

    Examples
    --------
    >>> import plotato as plt
    >>> metrics = ["Accuracy", "Precision", "Recall", "Calibration", "Throughput"]
    >>> profiles = {
    ...     "Model A": [0.91, 0.88, 0.86, 0.82, 0.74],
    ...     "Model B": [0.85, 0.84, 0.90, 0.89, 0.92],
    ... }
    >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.6)
    >>> plt.plot_types.radar(ax, profiles, labels=metrics, vmax=1.0, legend="ur")
    >>> ax.format(title="Classifier Benchmark Profile")
    >>> fig.save("radar_classifier_profile.svg")
    """
    from . import extra_plots as _extra_plots

    return _extra_plots.radar(ax, values, labels=labels, **kwargs)


def _taylor_xy(
    correlation: ArrayLike, stddev: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    corr = np.clip(np.asarray(correlation, dtype=np.float64), -1.0, 1.0)
    std = np.asarray(stddev, dtype=np.float64)
    x = std * corr
    y = std * np.sqrt(np.maximum(0.0, 1.0 - corr * corr))
    return x, y


def plot_corr(
    ax: Axes,
    correlation: ArrayLike,
    stddev: ArrayLike,
    *,
    color: str | None = None,
    linestyle: str | None = None,
    linewidth: float | None = None,
    marker: str | None = "o",
    markersize: float | None = 5.0,
    label: str | None = None,
    alpha: float = 1.0,
    **kwargs: Any,
) -> Any:
    r"""Plot ``(correlation, stddev)`` curves or markers on a Taylor diagram axes.

    Converts Pearson correlation ``r in [-1, 1]`` and standard deviation
    ``sigma >= 0`` into Taylor Cartesian coordinates
    ``(sigma * r, sigma * sqrt(1 - r^2))`` and delegates rendering to
    ``ax.plot()``.

    Parameters
    ----------
    ax : Axes
        Target Taylor-diagram axes (typically created with ``proj="taylor"``).
    correlation : float or array-like
        Pearson correlation coefficient(s) clipped to ``[-1, 1]``. Accepts a
        scalar or 1D sequence matching ``stddev``.
    stddev : float or array-like
        Standard deviation value(s) defining radial distance from the origin.
        Accepts a scalar or 1D sequence matching ``correlation``.
    color : str or None, optional
        Stroke and marker color string.
    linestyle : str or None, optional
        Line style connecting successive points (e.g. ``'-'``, ``'--'``,
        ``'none'``).
    linewidth : float or None, optional
        Connecting line width in points.
    marker : str or None, default 'o'
        Marker glyph placed at each ``(correlation, stddev)`` coordinate.
    markersize : float or None, default 5.0
        Marker diameter in points.
    label : str or None, optional
        Legend label for the plotted series.
    alpha : float, default 1.0
        Opacity in ``[0, 1]``.
    **kwargs : Any
        Additional keyword arguments forwarded directly to ``ax.plot()`` (such
        as ``edgecolor``, ``edgewidth``, or ``zorder``).

    Returns
    -------
    Axes
        The handle returned by ``ax.plot()``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> corr = np.array([0.78, 0.86, 0.91, 0.95])
    >>> std = np.array([1.28, 1.14, 1.05, 0.98])
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
    >>> plt.plot_types.plot_corr(
    ...     ax, corr, std, color="#1d4ed8", linestyle="--", marker="o", label="Ensemble"
    ... )
    >>> ax.format(xlabel="Standard deviation ($\\sigma_x$)", ylabel="Standard deviation ($\\sigma_y$)")
    >>> ax.legend(loc="ur")
    >>> fig.save("plot_corr_taylor.svg")
    """
    x, y = _taylor_xy(correlation, stddev)
    return ax.plot(
        x,
        y,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        marker=marker,
        markersize=markersize,
        label=label,
        alpha=float(alpha),
        **kwargs,
    )


def scatter_corr(
    ax: Axes,
    correlation: ArrayLike,
    stddev: ArrayLike,
    *,
    s: SizeLike | None = None,
    c: ColorLike | ColorSequence | None = None,
    color: str | None = None,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    marker: str | None = "o",
    label: str | None = None,
    alpha: float = 1.0,
    **kwargs: Any,
) -> Any:
    r"""Scatter ``(correlation, stddev)`` points on a Taylor diagram axes.

    Maps Pearson correlation ``r in [-1, 1]`` and standard deviation
    ``sigma >= 0`` to Taylor Cartesian coordinates
    ``(sigma * r, sigma * sqrt(1 - r^2))`` and delegates rendering to
    ``ax.scatter()``.

    Parameters
    ----------
    ax : Axes
        Target Taylor-diagram axes (typically created with ``proj="taylor"``).
    correlation : float or array-like
        Pearson correlation coefficient(s) clipped to ``[-1, 1]``. Accepts a
        scalar or 1D sequence matching ``stddev``.
    stddev : float or array-like
        Standard deviation value(s) defining radial distance from the origin.
        Accepts a scalar or 1D sequence matching ``correlation``.
    s : float or array-like or None, optional
        Marker area(s) in points squared. Accepts a scalar or 1D array matching
        the number of plotted models.
    c : str, sequence of str, or array-like of float, optional
        Per-point colors or numeric values mapped through ``cmap`` and
        ``vmin``/``vmax``.
    color : str or None, optional
        Uniform marker color when ``c`` is not color-mapped.
    cmap : str or Colormap or None, optional
        Colormap used to map numeric ``c`` values.
    vmin : float or None, optional
        Lower normalization limit for numeric ``c``.
    vmax : float or None, optional
        Upper normalization limit for numeric ``c``.
    marker : str or None, default 'o'
        Marker symbol drawn at each point.
    label : str or None, optional
        Legend label for the scatter collection.
    alpha : float, default 1.0
        Marker opacity in ``[0, 1]``.
    **kwargs : Any
        Additional keyword arguments forwarded directly to ``ax.scatter()``
        (such as ``edgecolor``, ``edgewidth``, or ``colorbar``).

    Returns
    -------
    Axes or Mappable
        The handle returned by ``ax.scatter()`` (a :class:`~plotato.axes.Mappable`
        when color-mapped via ``c``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> corr = np.array([0.74, 0.82, 0.88, 0.93, 0.96])
    >>> std = np.array([1.35, 1.22, 1.08, 0.97, 1.02])
    >>> bias = np.array([-0.4, -0.15, 0.05, 0.12, 0.28])
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
    >>> plt.plot_types.scatter_corr(
    ...     ax, corr, std, s=55.0, c=bias, cmap="coolwarm", vmin=-0.5, vmax=0.5,
    ... )
    >>> ax.format(xlabel="Standard deviation ($\\sigma_x$)", ylabel="Standard deviation ($\\sigma_y$)")
    >>> fig.save("scatter_corr_taylor.svg")
    """
    x, y = _taylor_xy(correlation, stddev)
    return ax.scatter(
        x,
        y,
        s=s,
        c=c,
        color=color,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        marker=marker,
        label=label,
        alpha=float(alpha),
        **kwargs,
    )
