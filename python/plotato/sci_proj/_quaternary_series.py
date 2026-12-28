"""Quaternary tetrahedral scatter and composition-path plotting helpers for Plotato."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from .._typing import ArrayLike, ColormapLike, DataContainer, GuidePlacement

import numpy as np
import numpy.typing as npt

from ..axes import Mappable, _ArtistHandle
from ._common import (
    coerce_1d_float64 as _coerce_1d_float64,
)
from ._common import (
    coerce_single_color_str as _coerce_color,
)
from ._common import (
    first_not_none,
    maybe_add_guides,
    resolve_colormap,
    unwrap_axes,
)
from ._quaternary_geometry import (
    ArrayOrColumn,
    ColorLike,
    _coerce_4_coords,
    _record_mappable,
    _resolve_camera,
)

if TYPE_CHECKING:
    from ..axes import Axes


def quaternary_scatter(
    ax: Axes,
    a: ArrayOrColumn,
    b: ArrayOrColumn,
    c: ArrayOrColumn,
    d: ArrayOrColumn,
    *,
    data: ArrayLike | DataContainer | None = None,
    azim: float | None = None,
    elev: float | None = None,
    color: ColorLike | None = None,
    c_values: ArrayOrColumn | None = None,
    cmap: ColormapLike | None = None,
    colormap: ColormapLike | None = None,
    cmap_kw: dict[str, Any] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    s: ArrayOrColumn | float | None = None,
    sizes: ArrayOrColumn | float | None = None,
    marker_size: float = 36.0,
    marker: str | None = "o",
    edgecolor: ColorLike | None = None,
    ec: ColorLike | None = None,
    edgewidth: float = 0.6,
    alpha: float = 0.9,
    label: str | None = None,
    drop_lines: bool = False,
    drop_line_color: ColorLike | None = None,
    drop_line_width: float = 0.7,
    drop_line_style: str | None = ":",
    drop_line_alpha: float = 0.45,
    depth_size_scale: float = 0.0,
    zorder: int | None = None,
    colorbar: GuidePlacement | None = None,
    colorbar_kw: dict[str, object] | None = None,
    legend: GuidePlacement | None = None,
    legend_kw: dict[str, object] | None = None,
) -> Mappable | _ArtistHandle:
    r"""Plot 4-component quaternary compositions ``(a, b, c, d)`` as depth-sorted scatter points.

    Automatically normalizes each point by ``a + b + c + d``, projects into the
    tetrahedron using the camera configured by :func:`quaternary_frame` (or
    explicit ``azim``/``elev``), sorts markers back-to-front by camera depth,
    and optionally draws vertical drop-lines to the ABC basal plane.

    Parameters
    ----------
    ax : Axes
        Target quaternary :class:`Axes` instance (typically initialized with
        :func:`quaternary_frame`).
    a : array-like or str
        1D component A fractions/percentages (or a column name in ``data``).
    b : array-like or str
        1D component B fractions/percentages matching ``a`` (or column name in
        ``data``).
    c : array-like or str
        1D component C fractions/percentages matching ``a`` (or column name in
        ``data``).
    d : array-like or str
        1D apex component D fractions/percentages matching ``a`` (or column
        name in ``data``).
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame, PyArrow Table, or
        column dict) used when coordinates, ``c_values``, or ``s`` are column
        names.
    azim : float or None, optional
        Camera azimuth angle in degrees. Inherits :func:`quaternary_frame`'s
        ``azim`` when ``None``.
    elev : float or None, optional
        Camera elevation angle in degrees. Inherits :func:`quaternary_frame`'s
        ``elev`` when ``None``.
    color : str, sequence of float, or None, optional
        Uniform marker face color when ``c_values`` is not provided.
    c_values : array-like, str, or None, optional
        1D numeric scalar property (e.g. liquidus temperature, hardness, or
        ionic conductivity) mapped through ``cmap``/``colormap``.
    cmap : str, Colormap, or None, optional
        Colormap name or :class:`Colormap` instance for ``c_values``.
    colormap : str, Colormap, or None, optional
        Long alias for ``cmap`` (used when ``cmap`` is ``None``).
    cmap_kw : dict or None, optional
        Optional keyword arguments forwarded to Plotato's colormap constructor
        (e.g. ``{'left': 0.1, 'right': 0.9}``).
    vmin : float or None, optional
        Lower normalization bound for colormapping ``c_values``.
    vmax : float or None, optional
        Upper normalization bound for colormapping ``c_values``.
    s : float, array-like, str, or None, optional
        Scalar marker area or per-point marker areas in points^2 (or column
        name in ``data``). Mutually exclusive with ``sizes``.
    sizes : float, array-like, str, or None, optional
        Long alias for ``s``. Mutually exclusive with ``s``.
    marker_size : float, default 36.0
        Default marker area in points^2 when neither ``s`` nor ``sizes`` is
        given.
    marker : str or None, default 'o'
        Scatter marker glyph (e.g. ``'o'``, ``'s'``, ``'^'``, ``'D'``).
    edgecolor : str, sequence of float, or None, optional
        Marker outline color.
    ec : str, sequence of float, or None, optional
        Short alias for ``edgecolor`` (used when ``edgecolor`` is ``None``).
    edgewidth : float, default 0.6
        Marker outline stroke width in points.
    alpha : float, default 0.9
        Marker opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label for this scatter series.
    drop_lines : bool, default False
        When ``True``, draw vertical drop-lines from each point straight down
        to its ``d = 0`` projection on the ABC basal triangle for 3D depth
        clarity.
    drop_line_color : str, sequence of float, or None, optional
        Stroke color for basal drop-lines.
    drop_line_width : float, default 0.7
        Stroke width in points for basal drop-lines.
    drop_line_style : str or None, default ':'
        Dash pattern for basal drop-lines.
    drop_line_alpha : float, default 0.45
        Opacity in ``[0, 1]`` for basal drop-lines.
    depth_size_scale : float, default 0.0
        Perspective marker-size scaling factor with camera depth (``0.0``
        disables depth scaling; positive values enlarge nearer points).
    zorder : int or None, optional
        Drawing order for the scatter markers and drop-lines.
    colorbar : bool, str, or None, optional
        When truthy (or a location string such as ``'right'``) and ``c_values``
        is given, attach a colorbar to ``ax``.
    colorbar_kw : dict or None, optional
        Additional keyword arguments forwarded to ``ax.colorbar()`` (such as
        ``{'label': 'Liquidus ($T$, K)'}``).
    legend : bool, str, or None, optional
        Optional legend placement (``True``, ``False``, or location string).
    legend_kw : dict or None, optional
        Additional keyword arguments forwarded to the legend builder.

    Returns
    -------
    Mappable or _ArtistHandle
        Returns a :class:`Mappable` when ``c_values`` is colormapped, otherwise
        an internal artist handle for legend tracking.

    Raises
    ------
    TypeError
        If both ``s`` and ``sizes`` are provided.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import quaternary_frame, quaternary_scatter
    >>> rng = np.random.default_rng(29)
    >>> comps = rng.dirichlet([2.2, 2.2, 2.2, 1.8], size=50)
    >>> conductivity = 10.0 * comps[:, 0] + 4.0 * comps[:, 3] + rng.normal(0.0, 0.3, 50)
    >>> fig, ax = plt.subplots(refwidth=4.2)
    >>> quaternary_frame(ax, labels=("Li2O", "La2O3", "ZrO2", "Al2O3"))
    >>> m = quaternary_scatter(
    ...     ax,
    ...     comps[:, 0],
    ...     comps[:, 1],
    ...     comps[:, 2],
    ...     comps[:, 3],
    ...     c_values=conductivity,
    ...     cmap="viridis",
    ...     drop_lines=True,
    ...     depth_size_scale=0.35,
    ...     colorbar="right",
    ...     colorbar_kw={"label": r"Conductivity ($\sigma$, mS/cm)"},
    ... )
    >>> fig.save("quaternary_scatter.svg")
    """
    handle, axes_id = unwrap_axes(ax)
    eff_azim, eff_elev = _resolve_camera(ax, azim, elev)
    a_arr, b_arr, c_arr, d_arr = _coerce_4_coords(a, b, c, d, data)

    if s is not None and sizes is not None:
        raise TypeError("Specify at most one of 's' or 'sizes'")
    raw_size = first_not_none(s, sizes)

    sizes_arr: npt.NDArray[np.float64] | None = None
    eff_marker_size = float(marker_size)
    if raw_size is not None:
        if not (data is not None and isinstance(raw_size, str)) and (
            isinstance(raw_size, (int, float, np.number))
            or (isinstance(raw_size, np.ndarray) and raw_size.ndim == 0)
        ):
            eff_marker_size = float(raw_size)
        else:
            sizes_arr = _coerce_1d_float64(raw_size, data=data, name="s")

    c_vals_arr: npt.NDArray[np.float64] | None = None
    resolved_cmap: str | None = None
    if c_values is not None:
        c_vals_arr = _coerce_1d_float64(c_values, data=data, name="c_values")
        resolved_cmap = resolve_colormap(
            ax, first_not_none(cmap, colormap), cmap_kw=cmap_kw, default=None
        )

    resolved_color = _coerce_color(color)
    resolved_ec = _coerce_color(first_not_none(edgecolor, ec))
    eff_marker = "o" if marker is None else str(marker)
    eff_alpha = float(alpha)
    eff_label = str(label) if label is not None else None

    handle.add_quaternary_scatter(
        axes_id,
        a_arr,
        b_arr,
        c_arr,
        d_arr,
        azim_deg=eff_azim,
        elev_deg=eff_elev,
        color=resolved_color,
        c_values=c_vals_arr,
        colormap=resolved_cmap,
        vmin=float(vmin) if vmin is not None else None,
        vmax=float(vmax) if vmax is not None else None,
        sizes=sizes_arr,
        marker_size=eff_marker_size,
        marker=eff_marker,
        edgecolor=resolved_ec,
        edgewidth=float(edgewidth),
        alpha=eff_alpha,
        label=eff_label,
        drop_lines=bool(drop_lines),
        drop_line_color=_coerce_color(drop_line_color),
        drop_line_width=float(drop_line_width),
        drop_line_style=":" if drop_line_style is None else str(drop_line_style),
        drop_line_alpha=float(drop_line_alpha),
        depth_size_scale=float(depth_size_scale),
        zorder=int(zorder) if zorder is not None else None,
    )

    mappable: Mappable | None = (
        _record_mappable(
            ax,
            c_vals_arr,
            resolved_cmap,
            float(vmin) if vmin is not None else None,
            float(vmax) if vmax is not None else None,
        )
        if (c_vals_arr is not None and resolved_cmap is not None)
        else None
    )
    maybe_add_guides(
        ax,
        mappable,
        colorbar=colorbar,
        colorbar_kw=colorbar_kw,
        legend=legend,
        legend_kw=legend_kw,
    )
    if mappable is not None:
        return mappable

    return _ArtistHandle(
        ax,
        kind="scatter",
        label=eff_label,
        color=resolved_color,
        edgecolor=resolved_ec,
        marker=eff_marker,
        alpha=eff_alpha,
        sizes=sizes_arr if sizes_arr is not None else [eff_marker_size],
    )


def quaternary_line(
    ax: Axes,
    a: ArrayOrColumn,
    b: ArrayOrColumn,
    c: ArrayOrColumn,
    d: ArrayOrColumn,
    *,
    data: ArrayLike | DataContainer | None = None,
    azim: float | None = None,
    elev: float | None = None,
    color: ColorLike | None = None,
    linewidth: float = 1.5,
    lw: float | None = None,
    linestyle: str | None = "-",
    ls: str | None = None,
    marker: str | None = "none",
    markersize: float = 4.5,
    ms: float | None = None,
    alpha: float = 1.0,
    label: str | None = None,
    zorder: int | None = None,
    legend: GuidePlacement | None = None,
    legend_kw: dict[str, object] | None = None,
) -> _ArtistHandle:
    """Plot a 4-component quaternary composition path ``(a, b, c, d)`` inside the tetrahedron.

    Ideal for liquidus cotectic boundaries, crystallization trajectories,
    reaction pathways, or distillation curves in 4-component phase space.

    Parameters
    ----------
    ax : Axes
        Target quaternary :class:`Axes` instance (typically initialized with
        :func:`quaternary_frame`).
    a : array-like or str
        Ordered 1D component A fractions/percentages (or column name in ``data``).
    b : array-like or str
        Ordered 1D component B fractions/percentages matching ``a``.
    c : array-like or str
        Ordered 1D component C fractions/percentages matching ``a``.
    d : array-like or str
        Ordered 1D apex component D fractions/percentages matching ``a``.
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame, PyArrow Table, or
        column dict) used when ``a``, ``b``, ``c``, ``d`` are column names.
    azim : float or None, optional
        Camera azimuth angle in degrees. Inherits :func:`quaternary_frame`'s
        ``azim`` when ``None``.
    elev : float or None, optional
        Camera elevation angle in degrees. Inherits :func:`quaternary_frame`'s
        ``elev`` when ``None``.
    color : str, sequence of float, or None, optional
        Trajectory stroke and marker color.
    linewidth : float, default 1.5
        Trajectory stroke width in points.
    lw : float or None, optional
        Short alias for ``linewidth``; takes precedence when provided.
    linestyle : str or None, default '-'
        Stroke dash pattern (``'-'``, ``'--'``, ``':'``, ``'-.'``, or ``None``).
    ls : str or None, optional
        Short alias for ``linestyle``; takes precedence when provided.
    marker : str or None, default 'none'
        Optional marker glyph placed at each trajectory vertex.
    markersize : float, default 4.5
        Marker size in points when ``marker`` is enabled.
    ms : float or None, optional
        Short alias for ``markersize``; takes precedence when provided.
    alpha : float, default 1.0
        Stroke and marker opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label for this composition trajectory.
    zorder : int or None, optional
        Drawing order for the trajectory line.
    legend : bool, str, or None, optional
        Optional legend placement (``True``, ``False``, or location string).
    legend_kw : dict or None, optional
        Additional keyword arguments forwarded to the legend builder.

    Returns
    -------
    _ArtistHandle
        Artist handle describing the plotted trajectory for legend integration.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import quaternary_frame, quaternary_line
    >>> t = np.linspace(0.0, 1.0, 40)
    >>> a = 0.65 * (1.0 - t) + 0.10 * t
    >>> b = 0.15 + 0.25 * np.sin(np.pi * t)
    >>> c = 0.10 + 0.30 * t
    >>> d = np.maximum(0.05, 1.0 - (a + b + c))
    >>> fig, ax = plt.subplots(refwidth=4.0)
    >>> quaternary_frame(ax, labels=("SiO2", "Al2O3", "CaO", "MgO"))
    >>> quaternary_line(
    ...     ax,
    ...     a,
    ...     b,
    ...     c,
    ...     d,
    ...     color="#b45309",
    ...     linewidth=2.0,
    ...     marker="o",
    ...     markersize=3.0,
    ...     label="Cotectic melt path",
    ...     legend="upper right",
    ... )
    >>> fig.save("quaternary_cotectic_path.svg")
    """
    handle, axes_id = unwrap_axes(ax)
    eff_azim, eff_elev = _resolve_camera(ax, azim, elev)
    a_arr, b_arr, c_arr, d_arr = _coerce_4_coords(a, b, c, d, data)

    resolved_color = _coerce_color(color)
    eff_lw = float(first_not_none(lw, linewidth))
    raw_ls = first_not_none(ls, linestyle)
    eff_ls = "none" if raw_ls is None else str(raw_ls)
    eff_marker = "none" if marker is None else str(marker)
    eff_ms = float(first_not_none(ms, markersize))
    eff_alpha = float(alpha)
    eff_label = str(label) if label is not None else None

    handle.add_quaternary_line(
        axes_id,
        a_arr,
        b_arr,
        c_arr,
        d_arr,
        azim_deg=eff_azim,
        elev_deg=eff_elev,
        color=resolved_color,
        linewidth=eff_lw,
        linestyle=eff_ls,
        marker=eff_marker,
        markersize=eff_ms,
        alpha=eff_alpha,
        label=eff_label,
        zorder=int(zorder) if zorder is not None else None,
    )
    maybe_add_guides(ax, None, legend=legend, legend_kw=legend_kw)

    return _ArtistHandle(
        ax,
        kind="line",
        label=eff_label,
        color=resolved_color,
        linewidth=eff_lw,
        linestyle=eff_ls,
        marker=eff_marker,
        markersize=eff_ms,
        alpha=eff_alpha,
    )
