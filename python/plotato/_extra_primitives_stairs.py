"""Stairs, ECDF, and Delaunay triplot plotting helpers for Plotato."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING
from ._typing import ArrayLike, DataContainer

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from .colors import Cycle
from .data import finite_runs as _finite_runs
from .rc import rc

# ---------------------------------------------------------------------------
# 3. Scientific Helpers: stairs, ecdf, triplot, bar_label
# ---------------------------------------------------------------------------


def stairs(
    ax: Axes,
    values: ArrayLike,
    edges: object = None,
    *,
    orientation: str = "vertical",
    baseline: object = 0.0,
    fill: bool = False,
    color: str | None = None,
    linewidth: float | None = None,
    alpha: float = 1.0,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    r"""Plot a staircase step function defined by bin ``values`` and ``edges``.

    Draws a piecewise-constant histogram/step outline (or filled bars to
    ``baseline``) across ``N`` intervals delimited by ``N + 1`` monotonic bin
    edges.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the staircase plot.
    values : 1D array-like
        Step heights of length ``N`` for each interval.
    edges : 1D array-like or None, optional
        Monotonic bin edge coordinates of length ``N + 1``. Defaults to
        ``0, 1, ..., N`` when ``None``.
    orientation : {'vertical', 'horizontal'}, default 'vertical'
        Step direction: ``'vertical'`` plots heights along y vs ``edges`` on x;
        ``'horizontal'`` swaps axes.
    baseline : float, array-like, or None, default 0.0
        Reference level for ``fill=True`` (and optional baseline edge). Accepts
        a scalar float, a 1D array of length ``N``, or ``None`` to leave the
        bottom unclosed.
    fill : bool, default False
        If ``True``, fill the region between ``values`` and ``baseline``.
    color : str or None, optional
        Stroke and fill color string; defaults to the next color in the axes
        property cycle.
    linewidth : float or None, optional
        Outline stroke width in points.
    alpha : float, default 1.0
        Opacity of the staircase line or fill in ``[0, 1]``.
    label : str or None, optional
        Legend label for the staircase series.
    **kwargs : Any
        Additional styling keyword arguments forwarded to the underlying
        line or polygon primitive (such as ``linestyle``, ``edgecolor``, or
        ``zorder``).

    Returns
    -------
    Axes
        The target axes containing the rendered staircase plot.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(5)
    >>> energies = rng.gamma(shape=4.0, scale=12.0, size=600)
    >>> counts, edges = np.histogram(energies, bins=18)
    >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.6)
    >>> plt.extra_plots.stairs(ax, counts, edges, fill=True, color="#0f766e", alpha=0.35)
    >>> ax.format(xlabel="Photon energy ($E$, keV)", ylabel="Counts ($N$)")
    >>> fig.save("stairs_photon_spectrum.svg")
    """
    is_horiz = str(orientation).strip().lower().startswith("h")
    vals = np.asarray(values, dtype=np.float64).ravel()
    n = int(vals.size)
    if n == 0:
        return ax

    if edges is None:
        edge_arr = np.arange(n + 1, dtype=np.float64)
    else:
        edge_arr = np.asarray(edges, dtype=np.float64).ravel()
        if edge_arr.size != n + 1:
            raise ValueError(
                f"stairs() edges length ({edge_arr.size}) must equal values length + 1 ({n + 1})"
            )

    col = (
        color if color is not None else kwargs.pop("c", Cycle(rc["cycle"]).color_at(0))
    )
    if "lw" in kwargs and linewidth is None:
        linewidth = kwargs.pop("lw")
    edgecolor = kwargs.pop("edgecolor", kwargs.pop("ec", None))
    edgewidth = kwargs.pop("edgewidth", None)
    hatch = kwargs.pop("hatch", None)

    if baseline is None:
        base_arr = np.full(n, 0.0, dtype=np.float64)
        has_baseline = False
    else:
        base_arr = np.broadcast_to(np.asarray(baseline, dtype=np.float64), (n,)).ravel()
        has_baseline = True

    valid = np.isfinite(vals) & np.isfinite(edge_arr[:-1]) & np.isfinite(edge_arr[1:])
    if has_baseline:
        valid = valid & np.isfinite(base_arr)

    labeled = False
    for s_idx, e_idx in _finite_runs(valid):
        v_run = vals[s_idx:e_idx]
        e_run = edge_arr[s_idx : e_idx + 1]
        b_run = base_arr[s_idx:e_idx]
        m = int(v_run.size)

        sx = np.repeat(e_run, 2)
        sy = np.empty(2 * m + 2, dtype=np.float64)
        sy[1:-1:2] = v_run
        sy[2:-1:2] = v_run

        if fill:
            sb = np.empty(2 * m + 2, dtype=np.float64)
            sb[0] = b_run[0]
            sb[1:-1:2] = b_run
            sb[2:-1:2] = b_run
            sb[-1] = b_run[-1]
            sy[0] = b_run[0]
            sy[-1] = b_run[-1]
            ec = edgecolor if edgecolor is not None else "none"
            ew = (
                float(edgewidth)
                if edgewidth is not None
                else (
                    float(linewidth)
                    if linewidth is not None
                    else (0.0 if ec == "none" else 0.8)
                )
            )
            if is_horiz:
                poly = np.vstack(
                    [
                        np.column_stack([sy, sx]),
                        np.column_stack([sb[::-1], sx[::-1]]),
                    ]
                )
            else:
                poly = np.vstack(
                    [
                        np.column_stack([sx, sy]),
                        np.column_stack([sx[::-1], sb[::-1]]),
                    ]
                )
            ax.add_polygon(
                poly,
                facecolor=col,
                edgecolor=ec,
                edgewidth=ew,
                alpha=float(alpha),
                hatch=hatch,
            )
            if label is not None and not labeled:
                lx, ly = (sy, sx) if is_horiz else (sx, sy)
                if ec != "none" and ew > 0.0:
                    ax.plot(
                        lx, ly, color=ec, linewidth=ew, alpha=float(alpha), label=label
                    )
                else:
                    ax.plot(
                        lx[:1], ly[:1], color=col, linewidth=0.0, alpha=0.0, label=label
                    )
                labeled = True
        else:
            if has_baseline:
                sy[0] = b_run[0]
                sy[-1] = b_run[-1]
                px, py = (sy, sx) if is_horiz else (sx, sy)
            else:
                px, py = (sy[1:-1], sx[1:-1]) if is_horiz else (sx[1:-1], sy[1:-1])
            ax.plot(
                px,
                py,
                color=col,
                linewidth=float(linewidth) if linewidth is not None else 1.4,
                alpha=float(alpha),
                label=label if not labeled else None,
                **kwargs,
            )
            labeled = True
    return ax


def ecdf(
    ax: Axes,
    data: ArrayLike | DataContainer,
    *,
    complementary: bool = False,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    r"""Plot an empirical cumulative distribution function (ECDF) or complementary CCDF.

    Computes the exact non-parametric step function ``F_n(x)`` (or
    ``1 - F_n(x)`` when ``complementary=True``) from finite observations without
    binning bias.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the ECDF curve.
    data : array-like
        1D (or flattenable) numeric sample values. Non-finite entries are
        ignored before sorting.
    complementary : bool, default False
        If ``True``, plot the survival / complementary CDF ``1 - F_n(x)``
        instead of ``F_n(x)``.
    color : str or None, optional
        Curve stroke color string; defaults to the next color in the axes cycle.
    linewidth : float or None, optional
        Curve stroke width in points.
    label : str or None, optional
        Legend label for the ECDF curve.
    **kwargs : Any
        Additional line styling keyword arguments forwarded to ``ax.plot()``
        (such as ``linestyle``, ``alpha``, or ``zorder``).

    Returns
    -------
    Axes
        The target axes containing the rendered ECDF step curve.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(14)
    >>> latency_a = rng.lognormal(mean=2.4, sigma=0.35, size=180)
    >>> latency_b = rng.lognormal(mean=2.7, sigma=0.40, size=180)
    >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.6)
    >>> plt.extra_plots.ecdf(ax, latency_a, label="Cache Hit")
    >>> plt.extra_plots.ecdf(ax, latency_b, label="Cache Miss")
    >>> ax.format(xlabel="Request latency ($t$, ms)", ylabel="Cumulative probability ($F$)")
    >>> ax.legend(loc="lr")
    >>> fig.save("ecdf_request_latency.svg")
    """
    vals = np.asarray(data, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return ax

    vals.sort(kind="mergesort")
    n = float(vals.size)
    uniq, counts = np.unique(vals, return_counts=True)
    cum = np.cumsum(counts) / n
    if complementary:
        probs = 1.0 - cum
        start_y = 1.0
    else:
        probs = cum
        start_y = 0.0

    xs = np.repeat(uniq, 2)
    ys = np.empty(2 * uniq.size, dtype=np.float64)
    ys[0] = start_y
    if uniq.size > 1:
        ys[1:-1:2] = probs[:-1]
        ys[2::2] = probs[:-1]
    ys[-1] = probs[-1]

    col = (
        color if color is not None else kwargs.pop("c", Cycle(rc["cycle"]).color_at(0))
    )
    if "lw" in kwargs and linewidth is None:
        linewidth = kwargs.pop("lw")
    lw = float(linewidth) if linewidth is not None else 1.5
    ax.plot(xs, ys, color=col, linewidth=lw, label=label, **kwargs)
    return ax


def _circumcircle_contains(
    ax_: float,
    ay_: float,
    bx_: float,
    by_: float,
    cx_: float,
    cy_: float,
    px_: float,
    py_: float,
) -> bool:
    orient = (bx_ - ax_) * (cy_ - ay_) - (by_ - ay_) * (cx_ - ax_)
    dx_a, dy_a = ax_ - px_, ay_ - py_
    dx_b, dy_b = bx_ - px_, by_ - py_
    dx_c, dy_c = cx_ - px_, cy_ - py_
    det = (
        (dx_a * dx_a + dy_a * dy_a) * (dx_b * dy_c - dx_c * dy_b)
        - (dx_b * dx_b + dy_b * dy_b) * (dx_a * dy_c - dx_c * dy_a)
        + (dx_c * dx_c + dy_c * dy_c) * (dx_a * dy_b - dx_b * dy_a)
    )
    return det > 1e-14 if orient > 0.0 else det < -1e-14


def _delaunay_2d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pure-Python/NumPy Bowyer-Watson 2D Delaunay triangulation for finite `(x, y)` points."""
    n = int(x.size)
    if n < 3:
        return np.empty((0, 3), dtype=np.int64)

    xmin, xmax = float(np.min(x)), float(np.max(x))
    ymin, ymax = float(np.min(y)), float(np.max(y))
    xspan = xmax - xmin
    yspan = ymax - ymin
    span = max(xspan, yspan)
    if span <= 1e-15:
        return np.empty((0, 3), dtype=np.int64)

    xn = (x - xmin) / span
    yn = (y - ymin) / span
    pts_x = xn.tolist() + [-10.0, 20.0, -10.0]
    pts_y = yn.tolist() + [-10.0, -10.0, 20.0]
    s0, s1, s2 = n, n + 1, n + 2
    tris: list[tuple[int, int, int]] = [(s0, s1, s2)]

    seen: set[tuple[float, float]] = set()
    for p_idx in range(n):
        px, py = pts_x[p_idx], pts_y[p_idx]
        key = (round(px, 12), round(py, 12))
        if key in seen:
            continue
        seen.add(key)

        bad: list[tuple[int, int, int]] = []
        keep: list[tuple[int, int, int]] = []
        for tri in tris:
            i0, i1, i2 = tri
            if _circumcircle_contains(
                pts_x[i0], pts_y[i0], pts_x[i1], pts_y[i1], pts_x[i2], pts_y[i2], px, py
            ):
                bad.append(tri)
            else:
                keep.append(tri)

        edge_counts: dict[tuple[int, int], tuple[int, int, int]] = {}
        for i0, i1, i2 in bad:
            for u, v in ((i0, i1), (i1, i2), (i2, i0)):
                ek = (u, v) if u < v else (v, u)
                if ek in edge_counts:
                    edge_counts[ek] = (edge_counts[ek][0] + 1, u, v)
                else:
                    edge_counts[ek] = (1, u, v)

        tris = keep
        for cnt, u, v in edge_counts.values():
            if cnt == 1:
                tris.append((u, v, p_idx))

    out: list[tuple[int, int, int]] = []
    for i0, i1, i2 in tris:
        if i0 < n and i1 < n and i2 < n:
            area2 = abs(
                (pts_x[i1] - pts_x[i0]) * (pts_y[i2] - pts_y[i0])
                - (pts_y[i1] - pts_y[i0]) * (pts_x[i2] - pts_x[i0])
            )
            if area2 > 1e-13:
                out.append((i0, i1, i2))
    return np.asarray(out, dtype=np.int64) if out else np.empty((0, 3), dtype=np.int64)


def triplot(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    triangles: ArrayLike | None = None,
    *,
    color: str | None = None,
    linewidth: float = 0.6,
    alpha: float = 0.8,
    label: str | None = None,
    **kwargs: Any,
) -> Any:
    r"""Plot an unstructured 2D triangular mesh wireframe.

    Draws triangle edges for explicit vertex connectivity ``triangles`` or
    automatically computes a pure-Python Bowyer-Watson Delaunay triangulation
    when ``triangles`` is omitted.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the triangular mesh.
    x : 1D array-like
        Vertex x-coordinates of length ``N`` (convertible to a 1D float64 array).
    y : 1D array-like
        Vertex y-coordinates of length ``N`` matching ``x``.
    triangles : 2D array-like of int of shape ``(T, 3)`` or None, optional
        Zero-based vertex index triplets defining each triangle. When ``None``,
        a 2D Delaunay triangulation is constructed automatically from ``(x, y)``.
    color : str or None, optional
        Wireframe edge stroke color; defaults to the active property cycle.
    linewidth : float, default 0.6
        Wireframe edge stroke width in points.
    alpha : float, default 0.8
        Opacity of mesh edges in ``[0, 1]``.
    label : str or None, optional
        Legend label attached to the wireframe series.
    **kwargs : Any
        Additional keyword arguments forwarded to ``ax.plot()`` (such as
        ``linestyle``, ``marker``, or ``zorder``).

    Returns
    -------
    Axes
        The target axes containing the rendered triangular mesh.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(9)
    >>> angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    >>> x = np.concatenate([np.cos(angles), rng.uniform(-0.7, 0.7, 18)])
    >>> y = np.concatenate([np.sin(angles), rng.uniform(-0.7, 0.7, 18)])
    >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.6)
    >>> plt.extra_plots.triplot(ax, x, y, color="#1d4ed8", linewidth=0.8)
    >>> ax.scatter(x, y, s=16.0, color="#0f172a")
    >>> ax.format(xlabel="Coordinate ($x$, mm)", ylabel="Coordinate ($y$, mm)", aspect="equal")
    >>> fig.save("triplot_delaunay_mesh.svg")
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(
            f"triplot() x length ({x_arr.size}) != y length ({y_arr.size})"
        )

    if triangles is None:
        valid = np.isfinite(x_arr) & np.isfinite(y_arr)
        valid_idx = np.flatnonzero(valid)
        if valid_idx.size < 3:
            return ax
        local_tris = _delaunay_2d(x_arr[valid_idx], y_arr[valid_idx])
        tri_arr = (
            valid_idx[local_tris]
            if local_tris.size > 0
            else np.empty((0, 3), dtype=np.int64)
        )
    else:
        tri_arr = np.asarray(triangles, dtype=np.int64)
        if tri_arr.ndim != 2 or tri_arr.shape[1] != 3:
            raise ValueError(
                f"triplot() triangles must have shape (M, 3), got {tri_arr.shape}"
            )

    if tri_arr.size == 0:
        return ax

    edges_set: set[tuple[int, int]] = set()
    for a, b, c in tri_arr:
        ia, ib, ic = int(a), int(b), int(c)
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            ek = (u, v) if u < v else (v, u)
            edges_set.add(ek)

    if not edges_set:
        return ax

    edge_pairs = np.asarray(sorted(edges_set), dtype=np.int64)
    m = edge_pairs.shape[0]
    ex = np.full(3 * m, np.nan, dtype=np.float64)
    ey = np.full(3 * m, np.nan, dtype=np.float64)
    ex[0::3] = x_arr[edge_pairs[:, 0]]
    ex[1::3] = x_arr[edge_pairs[:, 1]]
    ey[0::3] = y_arr[edge_pairs[:, 0]]
    ey[1::3] = y_arr[edge_pairs[:, 1]]

    col = (
        color if color is not None else kwargs.pop("c", Cycle(rc["cycle"]).color_at(0))
    )
    if "lw" in kwargs:
        linewidth = float(kwargs.pop("lw"))
    ax.plot(
        ex,
        ey,
        color=col,
        linewidth=float(linewidth),
        alpha=float(alpha),
        label=label,
        **kwargs,
    )
    return ax
