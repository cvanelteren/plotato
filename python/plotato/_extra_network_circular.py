"""Chord, parallel coordinates, and radar plotting helpers for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING
from ._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
)

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._bridge import axes_bridge
from ._extra_helpers import _pick_colors


class _GraphOffsetProxy:
    """Lightweight offset-array proxy matching Matplotlib collection `.get_offsets()`."""

    def __init__(self, offsets: np.ndarray) -> None:
        self._offsets = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)

    def get_offsets(self) -> np.ndarray:
        return self._offsets


@dataclass
class _TreeNode:
    name: str = ""
    length: float | None = None
    children: list[_TreeNode] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 2. Specialized Scientific, Network, Bio & Geo Plots
# ---------------------------------------------------------------------------


def chord(
    ax: Axes,
    matrix: ArrayLike,
    labels: Sequence[str] | None = None,
    colors: ColorLike | ColorSequence | None = None,
    gap_deg: float = 1.2,
    alpha: float = 0.52,
    radius: float = 1.0,
    inner_radius: float = 0.94,
    fontsize: float = 8.2,
    show_labels: bool = True,
    rotate_labels: bool = False,
    start_angle_deg: float = 90.0,
) -> Any:
    r"""Draw a circular chord diagram with annular sector arcs and quadratic-Bezier ribbons.

    Visualizes pairwise directed or symmetric flow magnitudes in a square
    non-negative matrix as proportional arcs around a circle connected by
    translucent quadratic-Bezier chords. Geometry is computed natively in Rust.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the chord diagram.
    matrix : 2D array-like or DataFrame
        Square ``(N, N)`` matrix of non-negative pairwise flow weights where
        entry ``(i, j)`` represents flow from node ``i`` to node ``j``.
        Non-finite or non-positive entries are treated as zero.
    labels : sequence of str or None, optional
        Display names for each of the ``N`` sectors. Inferred from
        ``matrix.index`` when available, otherwise ``'N0'``, ``'N1'``, etc.
    colors : str, sequence of str, or Cycle, optional
        Per-sector color palette; defaults to the active Plotato color cycle.
    gap_deg : float, default 1.2
        Angular gap in degrees separating adjacent outer sector arcs.
    alpha : float, default 0.52
        Opacity of the interior chord ribbons in ``[0, 1]``.
    radius : float, default 1.0
        Outer radius of the annular sector ring in axes data units.
    inner_radius : float, default 0.94
        Inner radius of the annular sector ring (must be strictly less than
        ``radius``).
    fontsize : float, default 8.2
        Font size in points for sector labels.
    show_labels : bool, default True
        Whether to render text labels outside each sector arc.
    rotate_labels : bool, default False
        If ``True``, rotate sector labels tangentially/radially along their
        arc mid-angle.
    start_angle_deg : float, default 90.0
        Starting angle in degrees (counter-clockwise from positive x-axis) for
        the first sector.

    Returns
    -------
    Axes
        The target axes containing the rendered chord diagram.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> migration = np.array([
    ...     [0.0, 18.0, 12.0, 7.0],
    ...     [14.0, 0.0, 22.0, 9.0],
    ...     [10.0, 16.0, 0.0, 15.0],
    ...     [6.0, 11.0, 19.0, 0.0],
    ... ])
    >>> regions = ["North", "East", "South", "West"]
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.8)
    >>> plt.extra_plots.chord(ax, migration, labels=regions, gap_deg=3.0, alpha=0.58)
    >>> ax.format(title="Inter-Regional Commuter Flows (k)")
    >>> fig.save("chord_commuter_flows.svg")
    """
    if labels is None and hasattr(matrix, "index"):
        labels = [str(v) for v in getattr(matrix, "index")]
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"chord() expects a square 2D matrix, got shape {mat.shape}")
    n = mat.shape[0]
    if n == 0:
        return ax

    mat = np.where(np.isfinite(mat) & (mat > 0.0), mat, 0.0)
    r_out = float(radius)
    r_in = float(inner_radius)
    if r_in >= r_out:
        raise ValueError("inner_radius must be strictly less than radius")

    node_labels = (
        [str(l) for l in labels] if labels is not None else [f"N{i}" for i in range(n)]
    )
    resolved_colors = _pick_colors(n, colors=colors) if colors is not None else None

    axes_bridge(ax).call_axes(
        "add_chord",
        np.ascontiguousarray(mat, dtype=np.float64),
        labels=node_labels,
        colors=resolved_colors,
        gap_deg=float(gap_deg),
        alpha=float(alpha),
        radius=r_out,
        inner_radius=r_in,
        fontsize=float(fontsize),
        show_labels=bool(show_labels),
        rotate_labels=bool(rotate_labels),
        start_angle_deg=float(start_angle_deg),
    )
    return ax


def parallel_coords(
    ax: Axes,
    data: ArrayLike | DataContainer,
    columns: Sequence[str] | None = None,
    *,
    groups: DataKeyOrArray | None = None,
    group_ids: Sequence[int] | None = None,
    group_labels: Sequence[str] | None = None,
    class_column: str | None = None,
    hue: DataKeyOrArray | None = None,
    normalize: bool = True,
    curved: bool = False,
    curve_steps: int = 16,
    linewidth: float = 1.25,
    alpha: float = 0.65,
    show_bounds: bool = True,
    colors: ColorLike | ColorSequence | None = None,
    legend: GuidePlacement | None = None,
) -> Any:
    r"""Draw a native parallel coordinates plot across multidimensional features.

    Maps each feature column onto a vertical axis spaced uniformly along x and
    connects each observation's values across axes with straight polylines or
    smooth cubic curves, optionally colored by class/group membership.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the parallel coordinates plot.
    data : 2D array-like, mapping of str to array-like, or DataFrame
        Multivariate dataset with shape ``(n_samples, n_features)`` (at least 2
        numeric columns), a dict mapping feature names to 1D arrays, or a
        pandas/Polars-like DataFrame.
    columns : sequence of str or None, optional
        Ordered feature column names to plot (or labels for 2D array columns).
        Defaults to all numeric/non-class columns in ``data``.
    groups : sequence of Any or str, optional
        Per-observation group/class values (length ``n_samples``), or a column
        name in ``data`` to use as the grouping variable.
    group_ids : sequence of int or None, optional
        Explicit integer group indices (length ``n_samples``) overriding
        ``groups``/``hue``.
    group_labels : sequence of str or None, optional
        Display names for each integer group in legend entries.
    class_column : str or None, optional
        Column name in a DataFrame or mapping ``data`` holding class labels.
    hue : sequence of Any or str, optional
        Seaborn-style alias for ``groups`` used when ``groups`` is ``None``.
    normalize : bool, default True
        If ``True``, min-max scale each feature column independently to
        ``[0, 1]`` so features with different units share the vertical span.
    curved : bool, default False
        If ``True``, connect adjacent vertical axes with smooth S-curves
        instead of straight line segments.
    curve_steps : int, default 16
        Number of interpolation vertices per segment when ``curved=True``.
    linewidth : float, default 1.25
        Stroke width in points for observation polylines.
    alpha : float, default 0.65
        Opacity of observation polylines in ``[0, 1]``.
    show_bounds : bool, default True
        Whether to annotate the minimum and maximum numeric bounds at the
        bottom and top of each feature axis.
    colors : str, sequence of str, or Cycle, optional
        Color palette mapped to groups; defaults to the active Plotato cycle.
    legend : bool, str, or None, optional
        If ``True`` (places legend at ``'ur'``) or a location string, attach a
        group legend to ``ax``.

    Returns
    -------
    Axes
        The target axes containing the rendered parallel coordinates plot.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(31)
    >>> n = 36
    >>> group = np.repeat(["Alloy A", "Alloy B", "Alloy C"], n // 3)
    >>> offsets = np.repeat([0.0, 1.4, -0.9], n // 3)
    >>> table = {
    ...     "Yield (MPa)": 320.0 + 45.0 * offsets + rng.normal(0.0, 18.0, n),
    ...     "Modulus (GPa)": 185.0 - 12.0 * offsets + rng.normal(0.0, 8.0, n),
    ...     "Ductility (%)": 14.0 - 2.5 * offsets + rng.normal(0.0, 1.4, n),
    ...     "Fatigue (MPa)": 210.0 + 30.0 * offsets + rng.normal(0.0, 12.0, n),
    ... }
    >>> fig, ax = plt.subplots(refwidth=4.8, refheight=2.8)
    >>> plt.extra_plots.parallel_coords(ax, table, groups=group, curved=True, legend="ur")
    >>> ax.format(title="Structural Alloy Property Trade-Offs")
    >>> fig.save("parallel_coords_alloys.svg")
    """
    eff_groups = groups if groups is not None else hue
    eff_class_col = class_column
    if eff_class_col is None and isinstance(eff_groups, str):
        eff_class_col = eff_groups
        eff_groups = None

    if hasattr(data, "columns") and hasattr(data, "__getitem__"):
        df_any: Any = data
        df_cols = [str(c) for c in df_any.columns]
        if eff_class_col is not None and eff_class_col in df_cols:
            eff_groups = list(df_any[eff_class_col])
            feat_cols = (
                [str(c) for c in columns]
                if columns is not None
                else [c for c in df_cols if c != eff_class_col]
            )
        else:
            feat_cols = [str(c) for c in columns] if columns is not None else df_cols
        mat = np.asarray(df_any[feat_cols].to_numpy(), dtype=np.float64)
        col_names = feat_cols
    elif isinstance(data, Mapping):
        all_keys = [str(k) for k in data.keys()]
        if eff_class_col is not None and eff_class_col in data:
            eff_groups = list(data[eff_class_col])
            feat_cols = (
                [str(c) for c in columns]
                if columns is not None
                else [k for k in all_keys if k != eff_class_col]
            )
        else:
            feat_cols = [str(c) for c in columns] if columns is not None else all_keys
        cols_arr = [np.asarray(data[c], dtype=np.float64).ravel() for c in feat_cols]
        mat = (
            np.column_stack(cols_arr)
            if cols_arr
            else np.empty((0, 0), dtype=np.float64)
        )
        col_names = feat_cols
    else:
        mat = np.asarray(data, dtype=np.float64)
        if mat.ndim != 2:
            raise ValueError(
                f"parallel_coords() expects a 2D array, dict, or DataFrame, got {mat.ndim}D"
            )
        col_names = (
            [str(c) for c in columns]
            if columns is not None
            else [f"F{i}" for i in range(mat.shape[1])]
        )

    if mat.ndim != 2 or len(col_names) < 2 or mat.shape[1] != len(col_names):
        raise ValueError(
            f"parallel_coords() requires at least 2 columns matching data width; "
            f"got {len(col_names)} columns for shape {mat.shape}"
        )

    n_rows, n_cols = mat.shape
    resolved_gids: list[int] | None = None
    resolved_glabels: list[str] | None = (
        [str(g) for g in group_labels] if group_labels is not None else None
    )

    if group_ids is not None:
        resolved_gids = [int(g) for g in group_ids]
        if len(resolved_gids) != n_rows:
            raise ValueError(
                f"group_ids length ({len(resolved_gids)}) != number of rows ({n_rows})"
            )
    elif eff_groups is not None:
        raw_g = (
            list(eff_groups)
            if isinstance(eff_groups, Sequence) and not isinstance(eff_groups, str)
            else np.asarray(eff_groups, dtype=object).ravel().tolist()
        )
        if len(raw_g) != n_rows:
            raise ValueError(
                f"groups length ({len(raw_g)}) != number of rows ({n_rows})"
            )
        seen: dict[object, int] = {}
        ordered_lbls: list[str] = []
        gids: list[int] = []
        for g in raw_g:
            if g not in seen:
                seen[g] = len(ordered_lbls)
                ordered_lbls.append(str(g))
            gids.append(seen[g])
        resolved_gids = gids
        if resolved_glabels is None:
            resolved_glabels = ordered_lbls

    n_groups = (
        len(resolved_glabels)
        if resolved_glabels is not None
        else (max(resolved_gids, default=0) + 1 if resolved_gids else 1)
    )
    resolved_colors = (
        _pick_colors(max(1, n_groups), colors=colors) if colors is not None else None
    )

    axes_bridge(ax).call_axes(
        "add_parallel_coords",
        col_names,
        np.ascontiguousarray(mat, dtype=np.float64),
        group_ids=resolved_gids,
        group_labels=resolved_glabels,
        normalize=bool(normalize),
        curved=bool(curved),
        curve_steps=int(curve_steps),
        linewidth=float(linewidth),
        alpha=float(alpha),
        show_bounds=bool(show_bounds),
        colors=resolved_colors,
    )

    if legend:
        loc = legend if isinstance(legend, str) else "ur"
        ax.legend(loc=loc)
    return ax


def radar(
    ax: Axes,
    values: ArrayLike | Mapping[str, Sequence[float]],
    labels: Sequence[str] | None = None,
    *,
    colors: ColorLike | ColorSequence | None = None,
    fill: bool = True,
    alpha: float | None = None,
    fill_alpha: float = 0.24,
    linewidth: float = 1.8,
    marker: str = "o",
    markersize: float = 3.8,
    series_labels: Sequence[str] | None = None,
    vmax: float | None = None,
    grid_rings: int | None = None,
    n_rings: int | None = None,
    show_labels: bool = True,
    r_lim: tuple[float, float] | None = None,
    circular: bool = False,
    bg_color: str | None = None,
    show_grid_label: bool | None = None,
    show_ring_labels: bool = True,
    grid_interval_ratio: float | None = None,
    start_angle_deg: float = 90.0,
    fontsize: float = 8.2,
    legend: GuidePlacement | None = None,
) -> Any:
    r"""Draw a native multi-variable radar (spider) chart across radial spokes.

    Plots one or more multivariate profiles as closed polygonal (or circular
    grid) rings on evenly spaced angular spokes, with geometry computed
    natively in Rust.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the radar chart.
    values : 1D array-like, 2D array-like, or mapping of str to sequence of float
        Variable scores across ``M >= 3`` spokes. Accepts a 1D vector of length
        ``M``, a 2D array of shape ``(n_series, M)``, or a mapping
        ``{series_name: values}`` whose keys supply default ``series_labels``.
    labels : sequence of str or None, optional
        Spoke labels placed around the outer ring (length ``M``). Defaults to
        ``'V0'``, ``'V1'``, etc.
    colors : str, sequence of str, or Cycle, optional
        Color palette assigned to each series; defaults to the active cycle.
    fill : bool, default True
        Whether to fill the interior of each closed radar polygon.
    alpha : float or None, optional
        Fill opacity override in ``[0, 1]`` (takes precedence over
        ``fill_alpha``).
    fill_alpha : float, default 0.24
        Interior polygon fill opacity in ``[0, 1]`` when ``alpha`` is ``None``.
    linewidth : float, default 1.8
        Stroke width in points for each radar outline.
    marker : str, default 'o'
        Marker symbol placed at each spoke vertex (pass ``''`` to omit).
    markersize : float, default 3.8
        Vertex marker diameter in points.
    series_labels : sequence of str or None, optional
        Legend labels for each series (inferred from dict keys when ``values``
        is a mapping).
    vmax : float or None, optional
        Upper radial limit when ``r_lim`` is not specified (lower limit
        defaults to ``0.0``).
    grid_rings : int or None, optional
        Number of concentric radial grid rings (used when ``n_rings`` is
        ``None``).
    n_rings : int or None, optional
        Explicit number of concentric radial grid rings (defaults to ``4``).
    show_labels : bool, default True
        Whether to display spoke variable labels around the perimeter.
    r_lim : tuple of (float, float) or None, optional
        Explicit ``(r_min, r_max)`` radial value range overriding ``vmax``.
    circular : bool, default False
        If ``True``, draw circular concentric grid rings instead of polygonal
        web rings.
    bg_color : str or None, optional
        Optional background fill color inside the outer radar boundary.
    show_grid_label : bool or None, optional
        Alias overriding ``show_ring_labels`` when provided.
    show_ring_labels : bool, default True
        Whether to annotate numeric tick values along the concentric grid
        rings.
    grid_interval_ratio : float or None, optional
        Fractional ring spacing in ``(0.05, 1.0]`` used to derive the ring
        count when neither ``n_rings`` nor ``grid_rings`` is given.
    start_angle_deg : float, default 90.0
        Angle in degrees for the first spoke (``90.0`` places it at 12 o'clock).
    fontsize : float, default 8.2
        Font size in points for spoke and ring labels.
    legend : bool, str, or None, optional
        If truthy (or a location string like ``'ur'``), attach a series legend.

    Returns
    -------
    Axes
        The target axes containing the rendered radar chart.

    Examples
    --------
    >>> import plotato as plt
    >>> axes_names = ["SNR", "Resolution", "Linearity", "Stability", "Dynamic Range"]
    >>> sensors = {
    ...     "Cryo Detector": [0.94, 0.88, 0.85, 0.91, 0.89],
    ...     "CMOS Array": [0.76, 0.95, 0.90, 0.82, 0.78],
    ... }
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.8)
    >>> plt.extra_plots.radar(
    ...     ax, sensors, labels=axes_names, vmax=1.0, circular=True, legend="ur"
    ... )
    >>> ax.format(title="Detector Performance Comparison")
    >>> fig.save("radar_detector_profile.svg")
    """
    if isinstance(values, Mapping):
        if series_labels is None:
            series_labels = [str(k) for k in values.keys()]
        mat = np.asarray([list(v) for v in values.values()], dtype=np.float64)
    else:
        arr = np.asarray(values, dtype=np.float64)
        mat = arr[None, :] if arr.ndim == 1 else arr
    if mat.ndim != 2:
        raise ValueError(f"radar() expects 1D/2D values or dict, got {mat.ndim}D")
    n_series, n_vars = mat.shape
    if n_vars < 3:
        raise ValueError("radar() requires at least 3 variables")

    eff_alpha = float(alpha) if alpha is not None else float(fill_alpha)
    if n_rings is not None:
        eff_rings = max(1, int(n_rings))
    elif grid_rings is not None:
        eff_rings = max(1, int(grid_rings))
    elif grid_interval_ratio is not None:
        ratio = max(0.05, min(1.0, float(grid_interval_ratio)))
        eff_rings = max(1, int(round(1.0 / ratio)))
    else:
        eff_rings = 4

    eff_show_ring_labels = (
        bool(show_grid_label) if show_grid_label is not None else bool(show_ring_labels)
    )
    if r_lim is not None:
        eff_r_lim: tuple[float, float] | None = (float(r_lim[0]), float(r_lim[1]))
    elif vmax is not None:
        eff_r_lim = (0.0, float(vmax))
    else:
        eff_r_lim = None

    ax_labels = (
        [str(l) for l in labels]
        if labels is not None
        else [f"V{i}" for i in range(n_vars)]
    )
    s_labels = [str(s) for s in series_labels] if series_labels is not None else None
    resolved_colors = (
        _pick_colors(n_series, colors=colors) if colors is not None else None
    )

    axes_bridge(ax).call_axes(
        "add_radar",
        ax_labels,
        np.ascontiguousarray(mat, dtype=np.float64),
        series_labels=s_labels,
        n_rings=eff_rings,
        circular=bool(circular),
        r_lim=eff_r_lim,
        fill=bool(fill),
        fill_alpha=eff_alpha,
        linewidth=float(linewidth),
        marker=str(marker),
        markersize=float(markersize),
        start_angle_deg=float(start_angle_deg),
        show_labels=bool(show_labels),
        show_ring_labels=eff_show_ring_labels,
        fontsize=float(fontsize),
        bg_color=bg_color,
        colors=resolved_colors,
    )

    if legend:
        loc = legend if isinstance(legend, str) else "ur"
        ax.legend(loc=loc)
    return ax


spider = radar


chord_diagram = chord
