"""Curved quiver stream-arrow plotting helper for Plotato."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TYPE_CHECKING
from ._typing import ArrayLike, ColorLike, ColorSequence, GuidePlacement, NormLike

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from . import _plotato as _native
from ._bridge import axes_bridge
from ._extra_flow_treemap import (
    _CurvedQuiverMappable,
    _make_curved_quiver_line_collection,
)
from .colors import Colormap, to_hex


def curved_quiver(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    u: ArrayLike,
    v: ArrayLike,
    density: float = 1.2,
    color: ColorLike | ColorSequence | None = None,
    cmap: str | Colormap | None = None,
    linewidth: object = 1.6,
    arrow_size: float = 6.5,
    alpha: float = 1.0,
    label: str | None = None,
    *,
    C: object = None,
    c: ColorLike | ColorSequence | None = None,
    grains: int | tuple[int, int] | None = None,
    scale: float = 1.0,
    uniform_length: bool = False,
    start_points: object = None,
    arrow_at_end: bool = True,
    n_steps: int = 16,
    norm: NormLike | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: GuidePlacement | None = None,
    colorbar_kw: Mapping[str, object] | None = None,
    zorder: int | None = None,
) -> Any:
    r"""Draw curved vector arrows using 4th-order Runge-Kutta (RK4) streamline integration.

    Integrates short curved trajectories through a 2D vector field ``(u, v)``
    starting from a regular seed grid (or custom ``start_points``) and caps
    each streamline segment with a tangent-aligned arrowhead.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the curved vector field.
    x : 1D or 2D array-like
        Grid x-coordinates (1D of length ``Nx`` or 2D meshgrid ``(Ny, Nx)``),
        or 1D scattered point x-coordinates when ``u`` and ``v`` are 1D.
    y : 1D or 2D array-like
        Grid y-coordinates (1D of length ``Ny`` or 2D meshgrid ``(Ny, Nx)``),
        or 1D scattered point y-coordinates when ``u`` and ``v`` are 1D.
    u : 1D or 2D array-like
        Horizontal velocity/vector component ``u(x, y)`` on the grid or at
        scattered points.
    v : 1D or 2D array-like
        Vertical velocity/vector component ``v(x, y)`` matching the shape of
        ``u``.
    density : float, default 1.2
        Seed grid density multiplier controlling how many curved arrows are
        drawn across the domain when ``grains`` and ``start_points`` are not
        set.
    color : str, RGB/RGBA tuple, or 2D scalar array, optional
        Uniform arrow color string/tuple, or a 2D scalar field used for
        colormapping when ``C`` and ``c`` are ``None``.
    cmap : str or Colormap or None, optional
        Colormap used to map scalar magnitudes (or ``C``/``c``) to arrow
        colors.
    linewidth : float or 2D array-like, default 1.6
        Constant stroke width in points, or a 2D scalar field of shape
        ``u.shape`` scaling per-arrow linewidth.
    arrow_size : float, default 6.5
        Relative arrowhead scale factor.
    alpha : float, default 1.0
        Opacity of arrow shafts and heads in ``[0, 1]``.
    label : str or None, optional
        Legend label attached to the first curved arrow.
    C : 1D or 2D array-like, optional
        Scalar field matching ``u.shape`` used to color each curved arrow
        through ``cmap`` and ``norm``.
    c : 1D or 2D array-like, optional
        Lowercase alias for ``C`` used when ``C`` is ``None``.
    grains : int or tuple of (int, int) or None, optional
        Explicit number of seed grid cells ``(nx, ny)`` (or scalar for both
        axes) overriding ``density``.
    scale : float, default 1.0
        Integration step-length multiplier scaling the arc length of each
        curved arrow.
    uniform_length : bool, default False
        If ``True``, normalize velocity magnitude during RK4 integration so all
        curved arrows share the same geometric arc length.
    start_points : 2D array-like of shape ``(K, 2)``, optional
        Explicit ``(x, y)`` seed coordinates replacing the automatic grid.
    arrow_at_end : bool, default True
        Whether to draw a triangular arrowhead at the downstream end of each
        integrated trajectory.
    n_steps : int, default 16
        Number of RK4 integration sub-steps per curved arrow.
    norm : Normalize, str, or None, optional
        Color normalizer instance or name applied to scalar arrow colors.
    vmin : float or None, optional
        Lower color-mapping bound for scalar colors.
    vmax : float or None, optional
        Upper color-mapping bound for scalar colors.
    colorbar : bool, str, or None, optional
        If truthy, automatically attach a colorbar when arrows are
        color-mapped.
    colorbar_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.colorbar()``.
    zorder : int or None, optional
        Drawing order relative to other axes layers.

    Returns
    -------
    Mappable or Axes
        Returns a :class:`~plotato.axes.Mappable` (exposing ``.lines``) when
        arrows are color-mapped, otherwise ``ax``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(-2.0, 2.0, 24)
    >>> y = np.linspace(-2.0, 2.0, 24)
    >>> X, Y = np.meshgrid(x, y)
    >>> U = -Y * np.exp(-0.25 * (X ** 2 + Y ** 2))
    >>> V = X * np.exp(-0.25 * (X ** 2 + Y ** 2))
    >>> speed = np.hypot(U, V)
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
    >>> plt.extra_plots.curved_quiver(
    ...     ax, X, Y, U, V, C=speed, cmap="viridis", density=1.1, colorbar=True,
    ...     colorbar_kw={"label": "Speed ($|\\mathbf{u}|$, m/s)"},
    ... )
    >>> ax.format(xlabel="Position ($x$, m)", ylabel="Position ($y$, m)", aspect="equal")
    >>> fig.save("curved_quiver_vortex.svg")
    """
    from .plot_types import (
        _bilinear_sample,
        _build_colorbar_kw,
        _eval_norm_array,
        _interpolate_vectors_to_grid,
        _resolve_color_mapping,
    )

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    scalar_input = C if C is not None else c
    if scalar_input is None and color is not None and not isinstance(color, str):
        is_rgb_tuple = (
            isinstance(color, (tuple, list))
            and len(color) in (3, 4)
            and all(isinstance(el, (int, float, np.number)) for el in color)
        )
        if not is_rgb_tuple:
            c_probe = np.asarray(color)
            if c_probe.ndim >= 2 or (
                c_probe.ndim == 1 and u_arr.ndim == 1 and c_probe.size == u_arr.size
            ):
                scalar_input = c_probe

    color_field: np.ndarray | None = None
    if u_arr.ndim == 1:
        x_arr, y_arr, u_arr, v_arr = _interpolate_vectors_to_grid(
            x_arr.ravel(), y_arr.ravel(), u_arr.ravel(), v_arr.ravel()
        )
        if scalar_input is not None:
            sc_1d = np.asarray(scalar_input, dtype=np.float64).ravel()
            if sc_1d.size == x_arr.ravel().size or sc_1d.size == np.asarray(x).size:
                _, _, color_field, _ = _interpolate_vectors_to_grid(
                    np.asarray(x, dtype=np.float64).ravel(),
                    np.asarray(y, dtype=np.float64).ravel(),
                    sc_1d,
                    sc_1d,
                )
    elif x_arr.ndim == 1 and y_arr.ndim == 1:
        x_arr, y_arr = np.meshgrid(x_arr, y_arr)

    if u_arr.ndim != 2 or v_arr.ndim != 2:
        raise ValueError(
            "curved_quiver() requires 2D vector arrays or 1D scatter vectors"
        )

    if scalar_input is not None and color_field is None:
        sc_arr = np.asarray(scalar_input, dtype=np.float64)
        if sc_arr.shape == u_arr.shape:
            color_field = sc_arr.copy()

    xg = np.asarray(x_arr[0, :], dtype=np.float64)
    yg = np.asarray(y_arr[:, 0], dtype=np.float64)
    if xg.size < 2 or yg.size < 2:
        return ax
    if xg[0] > xg[-1]:
        xg = xg[::-1]
        u_arr = u_arr[:, ::-1]
        v_arr = v_arr[:, ::-1]
        if color_field is not None:
            color_field = color_field[:, ::-1]
    if yg[0] > yg[-1]:
        yg = yg[::-1]
        u_arr = u_arr[::-1, :]
        v_arr = v_arr[::-1, :]
        if color_field is not None:
            color_field = color_field[::-1, :]

    xmin, xmax = float(xg[0]), float(xg[-1])
    ymin, ymax = float(yg[0]), float(yg[-1])
    dx_dom = max(1e-12, xmax - xmin)
    dy_dom = max(1e-12, ymax - ymin)

    if grains is None:
        base_g = max(5, int(round(11.0 * np.sqrt(max(0.2, float(density)) / 1.2))))
        gx_n, gy_n = base_g, base_g
    elif isinstance(grains, tuple):
        gx_n, gy_n = max(2, int(grains[0])), max(2, int(grains[1]))
    else:
        gx_n = gy_n = max(2, int(grains))

    seeds_arg = (
        np.ascontiguousarray(
            np.asarray(start_points, dtype=np.float64).reshape(-1, 2), dtype=np.float64
        )
        if start_points is not None
        else None
    )

    speed_grid = np.hypot(u_arr, v_arr)
    finite_sp = speed_grid[np.isfinite(speed_grid)]
    if finite_sp.size == 0 or float(np.max(finite_sp)) <= 1e-15:
        return ax

    cell_len = min(dx_dom / max(1, gx_n), dy_dom / max(1, gy_n))

    lw_is_array = (
        linewidth is not None
        and not isinstance(linewidth, (int, float, np.number))
        and np.asarray(linewidth).ndim >= 2
    )
    lw_field = np.asarray(linewidth, dtype=np.float64) if lw_is_array else None
    scalar_lw = (
        1.1
        if lw_is_array or linewidth is None
        else float(np.asarray(linewidth, dtype=np.float64))
    )
    rk_steps = max(4, int(n_steps))

    trajectories: list[np.ndarray] = []
    traj_tangents: list[tuple[float, float]] = []
    traj_cvals: list[float] = []
    traj_lws: list[float] = []

    res = _native.compute_curved_quiver(
        np.ascontiguousarray(xg, dtype=np.float64),
        np.ascontiguousarray(yg, dtype=np.float64),
        np.ascontiguousarray(u_arr, dtype=np.float64),
        np.ascontiguousarray(v_arr, dtype=np.float64),
        density=float(density),
        grains=(int(gx_n), int(gy_n)),
        start_points=seeds_arg,
        scale=float(scale),
        uniform_length=bool(uniform_length),
        n_steps=int(rk_steps),
        integrator="rk4",
        arrow_size=float(arrow_size),
    )
    for tx_arr, ty_arr, (ux, uy), sp0, _head in res["trajectories"]:
        arr_pts = np.column_stack([tx_arr, ty_arr])
        trajectories.append(arr_pts)
        traj_tangents.append((float(ux), float(uy)))
        x0_s, y0_s = float(arr_pts[0, 0]), float(arr_pts[0, 1])
        if color_field is not None:
            mid = arr_pts[len(arr_pts) // 2]
            cv = _bilinear_sample(xg, yg, color_field, float(mid[0]), float(mid[1]))
            if not np.isfinite(cv):
                cv = _bilinear_sample(xg, yg, color_field, x0_s, y0_s)
            traj_cvals.append(cv if np.isfinite(cv) else float(sp0))
        else:
            traj_cvals.append(float(sp0))
        if lw_field is not None:
            lwv = _bilinear_sample(xg, yg, lw_field, x0_s, y0_s)
            traj_lws.append(max(0.35, lwv) if np.isfinite(lwv) else 1.1)
        else:
            traj_lws.append(scalar_lw)

    if not trajectories:
        return ax

    mappable = None
    use_cmap = cmap is not None or color_field is not None or norm is not None
    if use_cmap:
        c_arr = np.asarray(traj_cvals, dtype=np.float64)
        finite_c = c_arr[np.isfinite(c_arr)]
        c_is_constant = finite_c.size > 0 and float(np.ptp(finite_c)) < 1e-12
        cm, eff_vmin, eff_vmax, eff_norm, ax_norm, resolved_levels = (
            _resolve_color_mapping(
                c_arr,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
            )
        )
        if c_is_constant and vmin is None and vmax is None:
            t_vals = np.full_like(c_arr, 0.5, dtype=np.float64)
        else:
            t_vals = _eval_norm_array(c_arr, eff_vmin, eff_vmax, eff_norm)
        traj_colors = [cm.sample(float(tv)) for tv in t_vals]
        lc = _make_curved_quiver_line_collection(
            trajectories,
            c_arr,
            cm,
            eff_vmin,
            eff_vmax,
            ax._id,
            resolved_levels,
            eff_norm,
            traj_colors,
            traj_lws,
            alpha,
        )
        mappable = _CurvedQuiverMappable(
            cm.to_plotato_name(),
            eff_vmin,
            eff_vmax,
            ax._id,
            levels=resolved_levels,
            norm=eff_norm,
            lines=lc,
        )
        ax._last_mappable = mappable
    else:
        if isinstance(color, str):
            fixed_col = color
        elif (
            isinstance(color, (tuple, list))
            and len(color) in (3, 4)
            and all(isinstance(el, (int, float, np.number)) for el in color)
        ):
            nums = tuple(float(np.asarray(el, dtype=np.float64)) for el in color)
            fixed_col = to_hex(nums)
        else:
            fixed_col = "#2b5b84"
        traj_colors = [fixed_col] * len(trajectories)

    head_len = 0.30 * cell_len * (float(arrow_size) / 4.5)
    head_half_w = 0.48 * head_len

    for idx, (pts_i, (ux, uy), col_i, lw_i) in enumerate(
        zip(trajectories, traj_tangents, traj_colors, traj_lws)
    ):
        ax.plot(
            pts_i[:, 0],
            pts_i[:, 1],
            color=col_i,
            linewidth=float(lw_i),
            alpha=float(alpha),
            label=label if idx == 0 else None,
            zorder=zorder,
        )
        if arrow_at_end:
            p_end = pts_i[-1]
            px_n, py_n = -uy, ux
            tip = np.array(
                [p_end[0] + 0.35 * head_len * ux, p_end[1] + 0.35 * head_len * uy]
            )
            base = np.array([tip[0] - head_len * ux, tip[1] - head_len * uy])
            p1 = np.array([base[0] + head_half_w * px_n, base[1] + head_half_w * py_n])
            p2 = np.array([base[0] - head_half_w * px_n, base[1] - head_half_w * py_n])
            ax.add_polygon(
                np.vstack([tip, p1, p2]),
                facecolor=col_i,
                edgecolor=col_i,
                edgewidth=0.0,
                alpha=float(alpha),
            )

    if not getattr(ax, "_user_xlim", False) and xmax > xmin:
        axes_bridge(ax).format(xlim=(xmin, xmax))
    if not getattr(ax, "_user_ylim", False) and ymax > ymin:
        axes_bridge(ax).format(ylim=(ymin, ymax))

    if mappable is not None and colorbar:
        cb_kw = _build_colorbar_kw(colorbar_kw, levels=mappable.levels, norm=ax_norm)
        ax.colorbar(mappable, **cb_kw)

    return mappable if mappable is not None else ax
