"""Flow-cytometry polygon gating normalization and plotting helpers for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from .._typing import DataContainer, DataKeyOrArray

if TYPE_CHECKING:
    from ..axes import Axes

import numpy as np
from numpy.typing import NDArray

from ..colors import resolve_cmap_name
from ..data import _is_pandas_dataframe, _is_polars_dataframe
from ._common import apply_axes_post, opt_int, opt_str, unwrap_axes, unwrap_container
from ._cytometry_circos_types import (
    CytometryGateResult,
    CytometryPlotMode,
    _norm_color,
    _norm_float_1d,
)


def _normalize_polygon_2d(polygon: Any) -> NDArray[np.float64]:
    """Coerce polygon vertices (ndarray, sequence of pairs, DataFrame, or dict) to ``(N, 2)`` float64."""
    if polygon is None:
        raise ValueError("'polygon' must not be None")
    polygon = unwrap_container(polygon, unwrap_pint=False)

    if isinstance(polygon, Mapping):
        if "x" in polygon and "y" in polygon:
            xs = _norm_float_1d(polygon["x"], name="polygon['x']")
            ys = _norm_float_1d(polygon["y"], name="polygon['y']")
            if xs.size != ys.size:
                raise ValueError(
                    f"polygon x length ({xs.size}) != y length ({ys.size})"
                )
            return np.ascontiguousarray(np.column_stack((xs, ys)), dtype=np.float64)
        raise ValueError("polygon mapping must contain 'x' and 'y' sequences")

    if _is_polars_dataframe(polygon) or _is_pandas_dataframe(polygon):
        cols = list(polygon.columns)
        if "x" in cols and "y" in cols:
            xs = _norm_float_1d("x", data=polygon, name="polygon['x']")
            ys = _norm_float_1d("y", data=polygon, name="polygon['y']")
            return np.ascontiguousarray(np.column_stack((xs, ys)), dtype=np.float64)
        if len(cols) == 2:
            return np.ascontiguousarray(polygon.to_numpy(), dtype=np.float64)
        raise ValueError(
            f"polygon DataFrame must have 2 columns or 'x'/'y' columns, got {cols!r}"
        )

    arr = np.asarray(polygon, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"polygon vertices must have shape (N, 2), got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _normalize_logicle_spec(
    spec: bool | Mapping[str, float] | Sequence[float] | None,
) -> bool | dict[str, float] | tuple[float, ...] | None:
    if spec is None or spec is False:
        return None
    if spec is True:
        return True
    if isinstance(spec, Mapping):
        return {str(k): float(v) for k, v in spec.items() if v is not None}
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        return tuple(float(v) for v in spec)
    raise TypeError(
        "logicle specification must be bool, Mapping ({t, m, w, a}), or tuple (t, m, w, a)"
    )


def cytometry_gate(
    ax: Axes,
    x: DataKeyOrArray,
    y: DataKeyOrArray,
    polygon: Any,
    *,
    data: DataContainer | None = None,
    label: str | None = None,
    logicle: bool | Mapping[str, float] | Sequence[float] = False,
    x_logicle: bool | Mapping[str, float] | Sequence[float] | None = None,
    y_logicle: bool | Mapping[str, float] | Sequence[float] | None = None,
    transform_gate_vertices: bool = False,
    plot_mode: CytometryPlotMode | str = "scatter",
    gate_edgecolor: Any = None,
    gate_facecolor: Any = None,
    gate_fill_alpha: float = 0.14,
    gate_linewidth: float = 1.7,
    gate_linestyle: str = "-",
    gated_color: Any = None,
    ungated_color: Any = None,
    marker_size: float = 8.0,
    point_alpha: float = 0.62,
    hexbin_gridsize: int = 40,
    hexbin_colormap: Any = "viridis",
    show_counts: bool = False,
    label_fontsize: float = 8.8,
    show_legend: bool = True,
    zorder: int | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
) -> CytometryGateResult:
    """Plot flow-cytometry events with a polygon gate and gated percentage annotation.

    Evaluates exact point-in-polygon membership in pure Rust (optionally after
    applying the Parks-Moore-Roederer Logicle biexponential transform), renders
    gated and ungated populations as scatter points or density hexbins, and
    annotates the gate polygon with population statistics.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which events and the gate polygon are rendered.
    x : array-like of float or str
        1D fluorescence or scatter measurements for the horizontal channel
        (length ``N``), or a column name in ``data``.
    y : array-like of float or str
        1D fluorescence or scatter measurements for the vertical channel
        (length ``N``), or a column name in ``data``.
    polygon : 2D ndarray, sequence of (x, y) pairs, Mapping, or DataFrame
        Closed or open polygon gate vertices in any of these formats: a 2D
        array of shape ``(K, 2)``, a sequence of ``(x, y)`` coordinate pairs,
        a dict with ``'x'`` and ``'y'`` sequences, or a 2-column (or ``'x'``/``'y'``)
        pandas/Polars DataFrame.
    data : pandas.DataFrame, polars.DataFrame, Mapping, or None, optional
        Optional tabular container from which string column names passed to
        ``x`` and ``y`` are extracted.
    label : str, optional
        Population name displayed inside the gate label badge (for example
        ``'CD4+ T cells'``).
    logicle : bool, Mapping of str to float, or sequence of float, default False
        Apply the Logicle biexponential transform to both axes unless overridden
        by ``x_logicle`` or ``y_logicle``. Pass ``True`` for standard defaults,
        a :class:`LogicleParams` dict ``{"t", "m", "w", "a"}``, or a 4-tuple.
    x_logicle : bool, Mapping of str to float, or sequence of float, optional
        Per-axis Logicle transform override for the x channel.
    y_logicle : bool, Mapping of str to float, or sequence of float, optional
        Per-axis Logicle transform override for the y channel.
    transform_gate_vertices : bool, default False
        If ``True``, apply the active Logicle transform to ``polygon`` vertices
        before membership testing and drawing (set ``False`` if ``polygon`` is
        already defined in transformed display coordinates).
    plot_mode : {'scatter', 'hexbin', 'overlay_only'}, default 'scatter'
        Event rendering mode: individual points (``'scatter'``), 2D density
        hexagons (``'hexbin'``), or gate overlay only (``'overlay_only'``) on
        top of an existing plot.
    gate_edgecolor : color-like or None, optional
        Polygon gate border color (hex string, named CSS color, or RGB/RGBA tuple).
    gate_facecolor : color-like or None, optional
        Polygon gate interior tint color (hex string, named CSS color, or RGB/RGBA).
    gate_fill_alpha : float, default 0.14
        Opacity in ``[0, 1]`` of the polygon gate interior fill.
    gate_linewidth : float, default 1.7
        Stroke width in points for the polygon gate boundary.
    gate_linestyle : str, default '-'
        Line style for the polygon gate boundary (``'-'``, ``'--'``, ``':'``, ``'-.'``).
    gated_color : color-like or None, optional
        Point color for events inside the gate in ``'scatter'`` mode (hex, named,
        or RGB/RGBA).
    ungated_color : color-like or None, optional
        Point color for events outside the gate in ``'scatter'`` mode (hex, named,
        or RGB/RGBA).
    marker_size : float, default 8.0
        Marker area in square points for scatter events.
    point_alpha : float, default 0.62
        Point opacity in ``[0, 1]`` for scatter events.
    hexbin_gridsize : int, default 40
        Number of hexagonal bins across the x-axis in ``'hexbin'`` mode.
    hexbin_colormap : str or Colormap, default 'viridis'
        Colormap name or Plotato :class:`Colormap` for ``'hexbin'`` density coloring.
    show_counts : bool, default False
        Whether to append raw event counts (``n / total``) alongside percentage
        in the gate annotation badge.
    label_fontsize : float, default 8.8
        Font size in points for the gate population label.
    show_legend : bool, default True
        Whether to show a legend distinguishing gated vs ungated events.
    zorder : int, optional
        Drawing layer order for cytometry events and gate overlay.
    xlabel : str, optional
        X-axis label override.
    ylabel : str, optional
        Y-axis label override.
    title : str, optional
        Axes title applied after plotting.

    Returns
    -------
    CytometryGateResult
        TypedDict containing ``total_events``, ``gated_events``, ``gated_pct``,
        ``centroid``, and boolean ``inside_mask``.

    Raises
    ------
    ValueError
        If ``polygon`` is ``None`` or does not coerce to shape ``(K, 2)``.
    TypeError
        If ``logicle``, ``x_logicle``, or ``y_logicle`` has an unsupported type.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(29)
    >>> fsc = np.concatenate([rng.normal(240.0, 55.0, 350), rng.normal(520.0, 60.0, 450)])
    >>> ssc = np.concatenate([rng.normal(380.0, 70.0, 350), rng.normal(190.0, 38.0, 450)])
    >>> lymph_gate = [(380.0, 100.0), (670.0, 100.0), (670.0, 290.0), (380.0, 290.0)]
    >>> fig, ax = plt.subplots(figsize=(5.4, 4.4))
    >>> res = plt.bio.cytometry_gate(
    ...     ax,
    ...     fsc,
    ...     ssc,
    ...     lymph_gate,
    ...     label="Lymphocytes",
    ...     show_counts=True,
    ...     title="PBMC Forward vs Side Scatter Gate",
    ...     xlabel="Forward scatter (FSC-A, a.u.)",
    ...     ylabel="Side scatter (SSC-A, a.u.)",
    ... )
    >>> fig.save("cytometry_gate.svg")
    """
    handle, axes_id = unwrap_axes(ax)
    res = handle.add_cytometry_gate(
        axes_id,
        _norm_float_1d(x, data=data, name="x"),
        _norm_float_1d(y, data=data, name="y"),
        _normalize_polygon_2d(polygon),
        gate_name=opt_str(label),
        plot_mode=str(plot_mode),
        x_logicle=_normalize_logicle_spec(logicle if x_logicle is None else x_logicle),
        y_logicle=_normalize_logicle_spec(logicle if y_logicle is None else y_logicle),
        transform_gate_vertices=bool(transform_gate_vertices),
        gate_edgecolor=_norm_color(gate_edgecolor),
        gate_facecolor=_norm_color(gate_facecolor),
        gate_fill_alpha=float(gate_fill_alpha),
        gate_linewidth=float(gate_linewidth),
        gate_linestyle=str(gate_linestyle),
        gated_color=_norm_color(gated_color),
        ungated_color=_norm_color(ungated_color),
        marker_size=float(marker_size),
        point_alpha=float(point_alpha),
        hexbin_gridsize=int(hexbin_gridsize),
        hexbin_colormap=resolve_cmap_name(hexbin_colormap) or "viridis",
        show_counts=bool(show_counts),
        label_fontsize=float(label_fontsize),
        show_legend=bool(show_legend),
        zorder=opt_int(zorder),
    )

    apply_axes_post(ax, xlabel=xlabel, ylabel=ylabel, title=title)
    return {
        "total_events": int(res["total_events"]),
        "gated_events": int(res["gated_events"]),
        "gated_pct": float(res["gated_pct"]),
        "centroid": (float(res["centroid"][0]), float(res["centroid"][1])),
        "inside_mask": np.asarray(res["inside_mask"], dtype=np.bool_),
    }
