"""Boxplot entrypoints for the pandas backend."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING
from ._typing import ArrayLike, DataContainer, DataKeyOrArray

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._pandas_backend_frame import (
    _apply_common_formatting,
    _resolve_layout,
    _select_df_columns,
)
from ._pandas_backend_plot import plot
from .data import _to_numpy_1d
from .figure import AxesGrid
from .figure import subplots as subplots


def boxplot(
    data: ArrayLike | DataContainer,
    column: object = None,
    by: DataKeyOrArray | None = None,
    ax: Axes | None = None,
    fontsize: float | str | None = None,
    rot: float = 0,
    grid: bool = True,
    figsize: tuple[float, float] | None = None,
    layout: tuple[int, int] | None = None,
    return_type: str | None = None,
    **kwargs: Any,
) -> Any:
    """Pandas backend ``boxplot`` implementation.

    Parameters
    ----------
    data : pandas.DataFrame or pandas.Series
        Tabular data source containing numeric values to summarize with boxplots.
    column : str or sequence of str, optional
        Column name(s) to include in the boxplot (defaults to all numeric columns).
    by : str or sequence, optional
        Grouping column(s) splitting ``data`` into per-group boxplot panels.
    ax : Axes, optional
        Existing target :class:`Axes` for single-panel boxplots.
    fontsize : float or str, optional
        Accepted for pandas ``boxplot`` signature compatibility.
    rot : float, default 0
        Rotation angle in degrees for x-axis tick labels.
    grid : bool, default True
        Display background gridlines on the boxplot axes.
    figsize : tuple of (float, float), optional
        Explicit figure ``(width, height)`` in inches.
    layout : tuple of (int, int), optional
        Explicit ``(nrows, ncols)`` layout when ``by`` creates multiple subplots.
    return_type : str, optional
        Accepted for pandas ``boxplot`` signature compatibility.
    **kwargs : Any
        Additional styling options forwarded to :func:`plot`.

    Returns
    -------
    Axes or AxesGrid
        Rendered boxplot :class:`Axes` (or :class:`AxesGrid` when ``by`` is set).
    """
    _ = (fontsize, return_type)
    groupby_fn = getattr(data, "groupby", None)
    if by is not None and callable(groupby_fn):
        grouped = groupby_fn(by)
        return boxplot_frame_groupby(
            grouped,
            subplots=True,
            column=column,
            rot=rot,
            grid=grid,
            ax=ax,
            figsize=figsize,
            layout=layout,
            **kwargs,
        )
    return plot(
        data,
        kind="box",
        y=column,
        ax=ax,
        figsize=figsize,
        grid=grid,
        rot=rot if rot else None,
        **kwargs,
    )


def boxplot_frame(
    data: ArrayLike | DataContainer,
    column: object = None,
    by: DataKeyOrArray | None = None,
    ax: Axes | None = None,
    fontsize: float | str | None = None,
    rot: float = 0,
    grid: bool = True,
    figsize: tuple[float, float] | None = None,
    layout: tuple[int, int] | None = None,
    return_type: str | None = None,
    **kwargs: object,
) -> object:
    """Pandas backend ``DataFrame.boxplot`` implementation.

    Parameters
    ----------
    data : pandas.DataFrame
        Input DataFrame containing numeric columns to summarize as boxplots.
    column : str or sequence of str, optional
        Column name(s) to include in the boxplot.
    by : str or sequence, optional
        Grouping column(s) splitting ``data`` into per-group boxplot panels.
    ax : Axes, optional
        Existing target :class:`Axes` for single-panel boxplots.
    fontsize : float or str, optional
        Accepted for pandas ``DataFrame.boxplot`` signature compatibility.
    rot : float, default 0
        Rotation angle in degrees for x-axis tick labels.
    grid : bool, default True
        Display background gridlines on the boxplot axes.
    figsize : tuple of (float, float), optional
        Explicit figure ``(width, height)`` in inches.
    layout : tuple of (int, int), optional
        Explicit ``(nrows, ncols)`` grid dimensions when ``by`` is set.
    return_type : str, optional
        Accepted for pandas signature compatibility.
    **kwargs : Any
        Additional styling options forwarded to :func:`boxplot`.

    Returns
    -------
    Axes or AxesGrid
        Rendered boxplot :class:`Axes` (or :class:`AxesGrid` when ``by`` is set).
    """
    return boxplot(
        data,
        column=column,
        by=by,
        ax=ax,
        fontsize=fontsize,
        rot=rot,
        grid=grid,
        figsize=figsize,
        layout=layout,
        return_type=return_type,
        **kwargs,
    )


def boxplot_frame_groupby(
    grouped: Any,
    subplots: bool = True,
    column: object = None,
    fontsize: float | str | None = None,
    rot: float = 0,
    grid: bool = True,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    layout: tuple[int, int] | None = None,
    sharex: bool = False,
    sharey: bool = True,
    **kwargs: object,
) -> object:
    """Pandas backend ``DataFrameGroupBy.boxplot`` implementation.

    Parameters
    ----------
    grouped : pandas.core.groupby.DataFrameGroupBy
        Grouped DataFrame yielding ``(group_key, group_df)`` pairs.
    subplots : bool, default True
        When ``True``, draw one subplot per group; when ``False``, combine all groups
        onto a single axes.
    column : str or sequence of str, optional
        Column name(s) to plot from each group DataFrame.
    fontsize : float or str, optional
        Accepted for pandas signature compatibility.
    rot : float, default 0
        Rotation angle in degrees for x-axis tick labels.
    grid : bool, default True
        Display background gridlines on the boxplot axes.
    ax : Axes, optional
        Existing target :class:`Axes` when ``subplots=False``.
    figsize : tuple of (float, float), optional
        Explicit figure ``(width, height)`` in inches.
    layout : tuple of (int, int), optional
        Explicit ``(nrows, ncols)`` grid dimensions when ``subplots=True``.
    sharex : bool, default False
        Share x-axis limits across group panels.
    sharey : bool, default True
        Share y-axis limits across group panels.
    **kwargs : Any
        Additional boxplot styling options forwarded to :func:`plot`.

    Returns
    -------
    Axes or AxesGrid
        Rendered :class:`AxesGrid` (when ``subplots=True``) or single :class:`Axes`.
    """
    _ = fontsize
    groups = list(grouped)
    if not groups:
        raise ValueError("Cannot draw boxplot for empty groupby object")
    if subplots:
        nrows, ncols = _resolve_layout(len(groups), layout)
        _, axs = globals()["subplots"](
            nrows=nrows,
            ncols=ncols,
            figsize=figsize,
            sharex=sharex,
            sharey=sharey,
        )
        ax_list = list(axs) if isinstance(axs, AxesGrid) else [axs]
        for idx, (grp_key, grp_df) in enumerate(groups):
            if idx >= len(ax_list):
                break
            plot(
                grp_df,
                kind="box",
                y=column,
                ax=ax_list[idx],
                grid=grid,
                title=str(grp_key),
                rot=rot if rot else None,
                **kwargs,
            )
        return axs

    if ax is None:
        _, ax = globals()["subplots"](figsize=figsize)
    arrays: list[np.ndarray] = []
    labels: list[str] = []
    for grp_key, grp_df in groups:
        cols = _select_df_columns(grp_df, y=column)
        for col_name in cols:
            arrays.append(_to_numpy_1d(grp_df[col_name]))
            labels.append(f"{grp_key}, {col_name}" if len(cols) > 1 else str(grp_key))
    assert ax is not None
    ax.boxplot(arrays, labels=labels)
    _apply_common_formatting(
        ax,
        grid=grid,
        rot=rot if rot else None,
    )
    return ax
