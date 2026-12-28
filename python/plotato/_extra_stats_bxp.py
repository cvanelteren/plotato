"""Pre-computed boxplot, spy, and matshow plotting helpers for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import ArrayLike, ColorLike, ColorSequence, ColormapLike

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._extra_helpers import _pick_colors
from .axes import Mappable
from .colors import contrasting_text_color, resolve_cmap_name


def bxp(
    ax: Axes,
    bxpstats: Sequence[Mapping[str, Any]],
    positions: Sequence[float] | None = None,
    vert: bool = True,
    widths: float | Sequence[float] = 0.5,
    color: ColorLike | ColorSequence | None = None,
    showfliers: bool = True,
) -> Any:
    r"""Render box-and-whisker plots directly from pre-computed summary statistics dicts.

    Matches Matplotlib's ``Axes.bxp`` interface by accepting dictionaries with
    pre-computed quartiles, whiskers, medians, and optional flier points rather
    than raw sample arrays.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the boxplots.
    bxpstats : sequence of mapping of str to Any
        Sequence of summary-statistic dicts, each requiring keys ``'med'``,
        ``'q1'``, ``'q3'``, ``'whislo'``, and ``'whishi'``, and optionally
        accepting ``'fliers'`` (1D array of outliers) and ``'label'`` (str).
    positions : sequence of float or None, optional
        Category-axis center coordinates for each box; defaults to
        ``1, 2, ..., len(bxpstats)``.
    vert : bool, default True
        If ``True``, draw vertical boxes; if ``False``, draw horizontal boxes.
    widths : float or sequence of float, default 0.5
        Width of each box in category-axis units.
    color : str, sequence of str, or Cycle, optional
        Fill color or per-box color sequence; defaults to the active cycle.
    showfliers : bool, default True
        Whether to scatter outlier points from each dict's ``'fliers'`` entry.

    Returns
    -------
    Axes
        The target axes containing the rendered boxplots.

    Examples
    --------
    >>> import plotato as plt
    >>> stats = [
    ...     {"label": "Lab A", "whislo": 4.1, "q1": 5.2, "med": 6.0, "q3": 6.8, "whishi": 7.9, "fliers": [8.7]},
    ...     {"label": "Lab B", "whislo": 4.8, "q1": 5.9, "med": 6.7, "q3": 7.4, "whishi": 8.5, "fliers": [3.9]},
    ...     {"label": "Lab C", "whislo": 4.5, "q1": 5.5, "med": 6.2, "q3": 7.1, "whishi": 8.2, "fliers": []},
    ... ]
    >>> fig, ax = plt.subplots(refwidth=4.0, refheight=2.8)
    >>> plt.extra_plots.bxp(ax, stats, widths=0.55, showfliers=True)
    >>> ax.format(ylabel="Measured concentration ($c$, mg/L)", title="Inter-Lab Assay Summary")
    >>> fig.save("bxp_interlab_summary.svg")
    """
    stats = list(bxpstats)
    n = len(stats)
    if n == 0:
        return ax

    pos_list = (
        [float(p) for p in positions]
        if positions is not None
        else [float(i + 1) for i in range(n)]
    )
    if len(pos_list) != n:
        raise ValueError(f"positions length ({len(pos_list)}) != bxpstats length ({n})")

    if isinstance(widths, (int, float, np.number)):
        w_list = [float(widths)] * n
    else:
        seq = list(widths)
        w_list = [float(seq[i % len(seq)]) for i in range(n)]

    col_list = _pick_colors(n, colors=color)
    tick_labels: list[str] = []
    has_labels = False

    for i, st in enumerate(stats):
        pos = pos_list[i]
        w = max(1e-6, w_list[i])
        col = col_list[i]
        med = float(st["med"])
        q1 = float(st["q1"])
        q3 = float(st["q3"])
        wlo = float(st.get("whislo", q1))
        whi = float(st.get("whishi", q3))
        cap_half = 0.25 * w
        box_span = max(1e-9, abs(q3 - q1))
        box_lo = min(q1, q3)
        med_col = contrasting_text_color(col)

        med_thick = max(1e-6, 0.012 * box_span)
        if vert:
            ax.plot([pos, pos], [wlo, q1], color="#22252A", linewidth=0.9)
            ax.plot([pos, pos], [q3, whi], color="#22252A", linewidth=0.9)
            ax.plot(
                [pos - cap_half, pos + cap_half],
                [wlo, wlo],
                color="#22252A",
                linewidth=0.9,
            )
            ax.plot(
                [pos - cap_half, pos + cap_half],
                [whi, whi],
                color="#22252A",
                linewidth=0.9,
            )
            ax.add_rect(
                pos - 0.5 * w,
                box_lo,
                w,
                box_span,
                facecolor=col,
                edgecolor="#22252A",
                edgewidth=0.8,
                alpha=0.92,
            )
            ax.add_rect(
                pos - 0.5 * w,
                med - 0.5 * med_thick,
                w,
                med_thick,
                facecolor="#22252A",
                edgecolor="#22252A",
                edgewidth=0.0,
                alpha=1.0,
            )
            if showfliers and "fliers" in st and st["fliers"] is not None:
                fl = np.asarray(st["fliers"], dtype=np.float64).ravel()
                fl = fl[np.isfinite(fl)]
                if fl.size > 0:
                    ax.scatter(
                        np.full(fl.size, pos),
                        fl,
                        s=16.0,
                        color=col,
                        edgecolor="#22252A",
                        edgewidth=0.6,
                        alpha=0.85,
                    )
        else:
            ax.plot([wlo, q1], [pos, pos], color="#22252A", linewidth=0.9)
            ax.plot([q3, whi], [pos, pos], color="#22252A", linewidth=0.9)
            ax.plot(
                [wlo, wlo],
                [pos - cap_half, pos + cap_half],
                color="#22252A",
                linewidth=0.9,
            )
            ax.plot(
                [whi, whi],
                [pos - cap_half, pos + cap_half],
                color="#22252A",
                linewidth=0.9,
            )
            ax.add_rect(
                box_lo,
                pos - 0.5 * w,
                box_span,
                w,
                facecolor=col,
                edgecolor="#22252A",
                edgewidth=0.8,
                alpha=0.92,
            )
            ax.add_rect(
                med - 0.5 * med_thick,
                pos - 0.5 * w,
                med_thick,
                w,
                facecolor="#22252A",
                edgecolor="#22252A",
                edgewidth=0.0,
                alpha=1.0,
            )
            if showfliers and "fliers" in st and st["fliers"] is not None:
                fl = np.asarray(st["fliers"], dtype=np.float64).ravel()
                fl = fl[np.isfinite(fl)]
                if fl.size > 0:
                    ax.scatter(
                        fl,
                        np.full(fl.size, pos),
                        s=16.0,
                        color=col,
                        edgecolor="#22252A",
                        edgewidth=0.6,
                        alpha=0.85,
                    )

        if "label" in st and st["label"] is not None:
            has_labels = True
            tick_labels.append(str(st["label"]))
        else:
            tick_labels.append(str(i + 1))

    if has_labels:
        if vert:
            ax.format(xticks=pos_list, xticklabels=tick_labels)
        else:
            ax.format(yticks=pos_list, yticklabels=tick_labels)
    return ax


def spy(
    ax: Axes,
    Z: ArrayLike,
    precision: float = 0.0,
    markersize: float = 4.0,
    color: str = "#22252A",
    aspect: str | float = "equal",
) -> Any:
    r"""Plot the sparsity pattern of a 2D dense array or SciPy-like sparse matrix.

    Marks every matrix entry whose absolute magnitude strictly exceeds
    ``precision`` using matrix indexing (row ``0`` at top, column ``0`` at left)
    for inspecting banded, block-diagonal, and finite-element matrices.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the sparsity pattern.
    Z : 2D array-like or SciPy-like sparse matrix
        Matrix to inspect. Supports dense 2D NumPy arrays as well as sparse
        objects exposing ``.tocoo()`` or ``.toarray()``.
    precision : float, default 0.0
        Threshold magnitude: entries with ``abs(val) > precision`` are plotted
        as non-zeros.
    markersize : float, default 4.0
        Marker diameter in points for each non-zero entry.
    color : str, default '#22252A'
        Marker color string for non-zero entries.
    aspect : str or float, default 'equal'
        Axes aspect ratio passed to ``ax.format(aspect=...)``.

    Returns
    -------
    Axes
        The target axes containing the rendered sparsity pattern.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> n = 24
    >>> A = np.diag(np.full(n, 4.0)) + np.diag(np.full(n - 1, -1.0), 1) + np.diag(np.full(n - 1, -1.0), -1)
    >>> A += np.diag(np.full(n - 6, -0.5), 6) + np.diag(np.full(n - 6, -0.5), -6)
    >>> fig, ax = plt.subplots(refwidth=3.4, refheight=3.4)
    >>> plt.extra_plots.spy(ax, A, markersize=5.0, color="#1e3a8a")
    >>> ax.format(xlabel="Column ($j$)", ylabel="Row ($i$)", title="2D Laplacian Stencil")
    >>> fig.save("spy_laplacian_sparsity.svg")
    """
    prec = float(precision)
    tocoo_fn = getattr(Z, "tocoo", None)
    if callable(tocoo_fn):
        coo: Any = tocoo_fn()
        nrows, ncols = int(coo.shape[0]), int(coo.shape[1])
        mask = np.abs(np.asarray(coo.data, dtype=np.float64)) > prec
        rows = np.asarray(coo.row, dtype=np.float64)[mask]
        cols = np.asarray(coo.col, dtype=np.float64)[mask]
    else:
        arr = np.asarray(Z, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"spy() expects a 2D matrix, got {arr.ndim}D")
        nrows, ncols = arr.shape
        nz_r, nz_c = np.nonzero(np.abs(arr) > prec)
        rows = nz_r.astype(np.float64)
        cols = nz_c.astype(np.float64)

    if rows.size > 0:
        ax.scatter(
            cols,
            rows,
            s=float(markersize) ** 2,
            marker="s",
            color=color,
            edgewidth=0.0,
        )
    ax.format(
        xlim=(-0.5, max(0.5, ncols - 0.5)),
        ylim=(-0.5, max(0.5, nrows - 0.5)),
        yreverse=True,
        aspect=aspect,
        grid=False,
    )
    return ax


def matshow(
    ax: Axes,
    Z: ArrayLike,
    cmap: ColormapLike | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    aspect: str | float = "equal",
    colorbar: bool = False,
    **kwargs: Any,
) -> Mappable:
    r"""Display a 2D numeric matrix as a raster image with top-left origin.

    Renders ``Z`` via ``ax.imshow(..., origin='upper')`` so row ``0`` appears
    at the top edge and columns increase left-to-right, matching linear algebra
    and matrix-display conventions.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to display the matrix.
    Z : 2D array-like
        Numeric matrix of shape ``(nrows, ncols)`` to color-map.
    cmap : str or Colormap or None, optional
        Colormap name or :class:`~plotato.colors.Colormap` instance.
    vmin : float or None, optional
        Lower bound of the color scale.
    vmax : float or None, optional
        Upper bound of the color scale.
    aspect : str or float, default 'equal'
        Axes aspect ratio (``'equal'`` renders square matrix cells).
    colorbar : bool, default False
        If ``True``, attach a colorbar next to the matrix image.
    **kwargs : Any
        Additional keyword arguments forwarded to ``ax.imshow()`` (such as
        ``alpha``, ``norm``, ``interpolation``, or ``colorbar_kw``).

    Returns
    -------
    Mappable
        Color-mapping handle returned by ``ax.imshow()``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> idx = np.arange(16, dtype=float)
    >>> cov = np.exp(-0.22 * np.abs(idx[:, None] - idx[None, :]))
    >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
    >>> plt.extra_plots.matshow(ax, cov, cmap="viridis", colorbar=True)
    >>> ax.format(xlabel="Index ($j$)", ylabel="Index ($i$)", title="Exponential Covariance Matrix")
    >>> fig.save("matshow_covariance.svg")
    """
    arr = np.asarray(Z, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"matshow() expects a 2D matrix, got {arr.ndim}D")
    nrows, ncols = arr.shape
    kwargs.pop("origin", None)
    kwargs.pop("extent", None)
    mappable = ax.imshow(
        arr,
        cmap=resolve_cmap_name(cmap),
        vmin=vmin,
        vmax=vmax,
        origin="lower",
        extent=[-0.5, ncols - 0.5, -0.5, nrows - 0.5],
        **kwargs,
    )
    ax.format(yreverse=True, aspect=aspect, grid=False)
    if colorbar:
        ax.colorbar(mappable)
    return mappable
