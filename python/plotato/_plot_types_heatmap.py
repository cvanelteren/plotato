"""Heatmap and shared area-series unpacking helpers for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import (
    ArrayLike,
    DataContainer,
    GuidePlacement,
    LabelLike,
    LevelsLike,
    NormLike,
)

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._plot_types_parametric import (
    _build_colorbar_kw,
    _eval_norm_array,
    _resolve_color_mapping,
)
from .colors import Colormap, contrasting_text_color
from .data import is_sequence_of_sequences


def heatmap(
    ax: Axes,
    data: ArrayLike | DataContainer,
    xlabels: Sequence[str] | None = None,
    ylabels: Sequence[str] | None = None,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    annot: bool = True,
    fmt: str | None = None,
    cbar: bool = False,
    cbar_label: str | None = None,
    annot_fontsize: float = 7.5,
    alpha: float = 1.0,
    origin: str = "lower",
    *,
    xticklabels: Sequence[str] | None = None,
    yticklabels: Sequence[str] | None = None,
    labels: bool | None = None,
    colorbar: GuidePlacement | None = None,
    aspect: object = 1.0,
    extend: str | None = None,
    norm: NormLike | None = None,
    levels: LevelsLike | None = None,
    discrete: bool | None = None,
    robust: bool | float | Sequence[float] = False,
    symmetric: bool = False,
    vcenter: float | None = None,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> Any:
    r"""Draw an annotated 2D matrix heatmap with optional colorbar and high-contrast cell text.

    Renders a 2D numeric array or DataFrame as a grid of color-mapped cells,
    automatically choosing light or dark annotation text per cell for WCAG
    contrast against the cell background color.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to render the heatmap.
    data : 2D array-like or DataFrame
        Matrix of numeric values with shape ``(nrows, ncols)``. When a
        pandas/Polars-like DataFrame is passed, its ``index`` and ``columns``
        populate default row and column tick labels.
    xlabels : sequence of str or None, optional
        Column tick labels along the x-axis (length ``ncols``).
    ylabels : sequence of str or None, optional
        Row tick labels along the y-axis (length ``nrows``).
    cmap : str or Colormap or None, optional
        Colormap name or :class:`~plotato.colors.Colormap` instance.
    vmin : float or None, optional
        Lower data limit for color mapping; inferred from ``data`` if ``None``.
    vmax : float or None, optional
        Upper data limit for color mapping; inferred from ``data`` if ``None``.
    annot : bool, default True
        Whether to draw formatted numeric value text inside each finite cell.
    fmt : str or None, optional
        Python format specification for cell text (e.g. ``'.2f'`` or
        ``'.1%'``). Defaults to ``SimpleFormatter(precision=2, zerotrim=True)``.
    cbar : bool, default False
        If ``True``, attach a colorbar next to the heatmap.
    cbar_label : str or None, optional
        Axis label placed on the attached colorbar.
    annot_fontsize : float, default 7.5
        Font size in points for cell value annotations.
    alpha : float, default 1.0
        Opacity of the rendered heatmap image in ``[0, 1]``.
    origin : {'lower', 'upper'}, default 'lower'
        Placement of row index ``0`` at the bottom (``'lower'``) or top
        (``'upper'``) of the axes.
    xticklabels : sequence of str or None, optional
        Alias for ``xlabels`` used when ``xlabels`` is ``None``.
    yticklabels : sequence of str or None, optional
        Alias for ``ylabels`` used when ``ylabels`` is ``None``.
    labels : bool or None, optional
        Alias overriding ``annot`` when provided.
    colorbar : bool, str, or None, optional
        Overrides ``cbar`` when provided; accepts ``True`` or a colorbar
        location string such as ``'r'`` or ``'b'``.
    aspect : float, str, or None, default 1.0
        Axes aspect ratio passed to ``ax.format(aspect=...)``; ``1.0`` draws
        square cells and ``None`` leaves the aspect unconstrained.
    extend : {'neither', 'both', 'min', 'max'} or None, optional
        Triangular out-of-range extension arrows drawn on the colorbar.
    norm : Normalize, str, or None, optional
        Color normalizer instance or name (e.g. ``'log'``, ``TwoSlopeNorm``).
    levels : int or sequence of float, optional
        Discrete color level count or explicit monotonic level edges.
    discrete : bool or None, optional
        Whether to quantize colors into discrete bands.
    robust : bool, float, or sequence of float, default False
        Compute ``vmin``/``vmax`` from robust percentiles instead of raw
        min/max.
    symmetric : bool, default False
        Center the color range symmetrically around zero or ``vcenter``.
    vcenter : float or None, optional
        Diverging midpoint value for two-slope color normalization.
    colorbar_kw : mapping of str to Any, optional
        Additional keyword arguments forwarded to ``ax.colorbar()``.

    Returns
    -------
    Mappable
        Color-mapping handle returned by the underlying image layer.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(11)
    >>> samples = rng.normal(size=(200, 4))
    >>> samples[:, 1] += 0.7 * samples[:, 0]
    >>> samples[:, 3] -= 0.5 * samples[:, 2]
    >>> corr = np.corrcoef(samples, rowvar=False)
    >>> names = ["Temp", "Flux", "Press", "Flow"]
    >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
    >>> plt.plot_types.heatmap(
    ...     ax, corr, xlabels=names, ylabels=names, cmap="coolwarm",
    ...     vmin=-1.0, vmax=1.0, fmt=".2f", cbar=True, cbar_label="Correlation ($r$)",
    ... )
    >>> ax.format(title="Sensor Correlation Matrix")
    >>> fig.save("heatmap_sensor_corr.svg")
    """
    eff_xlabels = xlabels if xlabels is not None else xticklabels
    eff_ylabels = ylabels if ylabels is not None else yticklabels
    if eff_xlabels is None and hasattr(data, "columns"):
        eff_xlabels = [str(v) for v in getattr(data, "columns")]
    if eff_ylabels is None and hasattr(data, "index"):
        eff_ylabels = [str(v) for v in getattr(data, "index")]
    eff_annot = bool(labels) if labels is not None else bool(annot)
    eff_cbar = (
        (colorbar is not None and colorbar is not False)
        if colorbar is not None
        else bool(cbar)
    )

    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"heatmap() expects a 2D array, got {arr.ndim}D")
    nrows, ncols = arr.shape
    cm, eff_vmin, eff_vmax, eff_norm, ax_norm, resolved_levels = _resolve_color_mapping(
        arr,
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
    mappable = ax.imshow(
        arr,
        cmap=cm,
        vmin=eff_vmin,
        vmax=eff_vmax,
        norm=ax_norm,
        origin=origin,
        extent=[-0.5, ncols - 0.5, -0.5, nrows - 0.5],
        alpha=float(alpha),
    )
    mappable.levels = resolved_levels
    mappable.norm = eff_norm

    is_lower = str(origin).strip().lower() == "lower"
    fmt_kw: dict[str, Any] = {"xgrid": False, "ygrid": False}
    if aspect is not None:
        fmt_kw["aspect"] = aspect
    if eff_xlabels is not None:
        fmt_kw["xticks"] = list(range(ncols))
        fmt_kw["xticklabels"] = [str(v) for v in eff_xlabels]
    if eff_ylabels is not None:
        lbls = [str(v) for v in eff_ylabels]
        if not is_lower:
            lbls = list(reversed(lbls))
        fmt_kw["yticks"] = list(range(nrows))
        fmt_kw["yticklabels"] = lbls
    ax.format(**fmt_kw)

    if eff_annot:
        from .tickers import SimpleFormatter

        default_fmt = (
            SimpleFormatter(precision=2, zerotrim=True) if fmt is None else None
        )
        for r in range(nrows):
            py = float(r) if is_lower else float(nrows - 1 - r)
            for c in range(ncols):
                val = float(arr[r, c])
                if not np.isfinite(val):
                    continue
                t = float(
                    _eval_norm_array(
                        np.asarray([val]), mappable.vmin, mappable.vmax, eff_norm
                    )[0]
                )
                txt_col = contrasting_text_color(cm.sample(t))
                txt = (
                    default_fmt(val)
                    if default_fmt is not None
                    else format(val, fmt or "")
                )
                ax.text(
                    float(c),
                    py,
                    txt,
                    color=txt_col,
                    fontsize=annot_fontsize,
                    ha="center",
                )

    if eff_cbar:
        cb_kw = _build_colorbar_kw(
            colorbar_kw,
            label=cbar_label,
            extend=extend,
            levels=resolved_levels,
            discrete=discrete,
            norm=ax_norm,
        )
        if isinstance(colorbar, str):
            cb_kw.setdefault("loc", colorbar)
        ax.colorbar(mappable, **cb_kw)
    return mappable


def _interpolate_vectors_to_grid(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    grid_n: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_1d = np.linspace(float(np.min(x)), float(np.max(x)), grid_n)
    y_1d = np.linspace(float(np.min(y)), float(np.max(y)), grid_n)
    gx, gy = np.meshgrid(x_1d, y_1d)
    dx = gx[:, :, None] - x[None, None, :]
    dy = gy[:, :, None] - y[None, None, :]
    dist2 = dx * dx + dy * dy + 1e-12
    w = 1.0 / dist2
    w_sum = np.sum(w, axis=2)
    gu = np.sum(w * u[None, None, :], axis=2) / w_sum
    gv = np.sum(w * v[None, None, :], axis=2) / w_sum
    return gx, gy, gu, gv


def _bilinear_sample(
    xg: np.ndarray,
    yg: np.ndarray,
    field: np.ndarray,
    px: float,
    py: float,
) -> float:
    if px < xg[0] or px > xg[-1] or py < yg[0] or py > yg[-1]:
        return float("nan")
    ix = int(np.searchsorted(xg, px, side="right")) - 1
    iy = int(np.searchsorted(yg, py, side="right")) - 1
    ix = max(0, min(xg.size - 2, ix))
    iy = max(0, min(yg.size - 2, iy))
    dx = xg[ix + 1] - xg[ix]
    dy = yg[iy + 1] - yg[iy]
    tx = (px - xg[ix]) / dx if dx > 1e-15 else 0.0
    ty = (py - yg[iy]) / dy if dy > 1e-15 else 0.0
    v00 = field[iy, ix]
    v10 = field[iy, ix + 1]
    v01 = field[iy + 1, ix]
    v11 = field[iy + 1, ix + 1]
    if not (
        np.isfinite(v00) and np.isfinite(v10) and np.isfinite(v01) and np.isfinite(v11)
    ):
        return float("nan")
    return float(
        (1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11
    )


def _unpack_area_series(
    coord_len: int,
    vals: Any,
    label: LabelLike | None,
) -> tuple[list[np.ndarray], list[str | None]]:
    if hasattr(vals, "columns") and hasattr(vals, "to_numpy"):
        cols = list(vals.columns)
        s_list = [
            np.asarray(vals[c].to_numpy(), dtype=np.float64).ravel() for c in cols
        ]
        if isinstance(label, Sequence) and not isinstance(label, (str, bytes)):
            s_labels: list[str | None] = [
                str(label[i]) if i < len(label) else None for i in range(len(s_list))
            ]
        else:
            s_labels = [str(c) for c in cols]
        return s_list, s_labels
    if hasattr(vals, "to_numpy") and not isinstance(vals, np.ndarray):
        s_list = [np.asarray(vals.to_numpy(), dtype=np.float64).ravel()]
        if label is not None:
            s_labels = [
                str(label)
                if not isinstance(label, Sequence) or isinstance(label, (str, bytes))
                else (str(label[0]) if label else None)
            ]
        elif getattr(vals, "name", None) is not None:
            s_labels = [str(vals.name)]
        else:
            s_labels = [None]
        return s_list, s_labels
    if isinstance(vals, Mapping):
        s_labels = [str(k) for k in vals.keys()]
        s_list = [np.asarray(v, dtype=np.float64).ravel() for v in vals.values()]
        return s_list, s_labels
    if isinstance(vals, np.ndarray) and vals.ndim == 2:
        if vals.shape[1] == coord_len and vals.shape[0] != coord_len:
            s_list = [
                np.asarray(vals[i], dtype=np.float64).ravel()
                for i in range(vals.shape[0])
            ]
        elif vals.shape[0] == coord_len and vals.shape[1] != coord_len:
            s_list = [
                np.asarray(vals[:, j], dtype=np.float64).ravel()
                for j in range(vals.shape[1])
            ]
        else:
            s_list = [
                np.asarray(vals[i], dtype=np.float64).ravel()
                for i in range(vals.shape[0])
            ]
    elif is_sequence_of_sequences(vals):
        s_list = [np.asarray(row, dtype=np.float64).ravel() for row in vals]
    else:
        s_list = [np.asarray(vals, dtype=np.float64).ravel()]

    if isinstance(label, Sequence) and not isinstance(label, (str, bytes)):
        lbls: list[str | None] = [
            str(label[i]) if i < len(label) else None for i in range(len(s_list))
        ]
    else:
        lbls = [label if i == 0 else None for i in range(len(s_list))]
    return s_list, lbls


def _is_multi_area_data(vals: object) -> bool:
    if hasattr(vals, "columns") and hasattr(vals, "to_numpy"):
        return True
    if isinstance(vals, np.ndarray) and vals.ndim == 2:
        return True
    return isinstance(vals, Mapping) or is_sequence_of_sequences(vals)


def _apply_area_df_ticks(
    ax: Axes | _AxesMixinHost, vals: Any, coord_len: int, *, horizontal: bool
) -> None:
    if not (hasattr(vals, "index") and hasattr(vals, "to_numpy")):
        return
    idx_vals = list(vals.index)
    if len(idx_vals) != coord_len or coord_len == 0:
        return
    if all(isinstance(v, str) for v in idx_vals) and hasattr(ax, "format"):
        pos = list(range(coord_len))
        lbls = [str(v) for v in idx_vals]
        if horizontal:
            ax.format(yticks=pos, yticklabels=lbls)
        else:
            ax.format(xticks=pos, xticklabels=lbls)


def _apply_area_guides(
    ax: Axes | _AxesMixinHost,
    *,
    legend: GuidePlacement | None = None,
    legend_kw: Mapping[str, Any] | None = None,
    colorbar: GuidePlacement | None = None,
    colorbar_kw: Mapping[str, object] | None = None,
) -> None:
    if hasattr(ax, "_maybe_add_guides"):
        ax._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=dict(colorbar_kw) if colorbar_kw is not None else None,
            legend=legend,
            legend_kw=dict(legend_kw) if legend_kw is not None else None,
        )
        return
    if legend is not None and legend is not False:
        lkw = dict(legend_kw) if legend_kw is not None else {}
        if isinstance(legend, str) and "loc" not in lkw:
            lkw["loc"] = legend
        ax.legend(**lkw)
