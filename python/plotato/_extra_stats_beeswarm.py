"""Beeswarm categorical distribution plotting helpers for Plotato."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    ColormapLike,
    DataContainer,
    DataKeyOrArray,
    LevelsLike,
    NormLike,
)

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from . import _plotato as _native
from ._extra_helpers import _normalize_groups, _pick_colors
from .data import is_sequence_of_sequences


def _normalize_feature_groups(feature_values: Any, n_groups: int) -> list[np.ndarray]:
    if hasattr(feature_values, "to_numpy"):
        fv = np.asarray(feature_values.to_numpy(), dtype=np.float64)
        if fv.ndim == 2:
            return [fv[:, i].ravel() for i in range(fv.shape[1])]
        return [fv.ravel()]
    if isinstance(feature_values, Mapping):
        return [
            np.asarray(v, dtype=np.float64).ravel() for v in feature_values.values()
        ]
    if isinstance(feature_values, (list, tuple)) and is_sequence_of_sequences(
        feature_values
    ):
        return [np.asarray(g, dtype=np.float64).ravel() for g in feature_values]
    fv_arr = np.asarray(feature_values, dtype=np.float64)
    if fv_arr.ndim == 2:
        if fv_arr.shape[1] == n_groups:
            return [fv_arr[:, i].ravel() for i in range(fv_arr.shape[1])]
        if fv_arr.shape[0] == n_groups:
            return [fv_arr[i, :].ravel() for i in range(fv_arr.shape[0])]
        return [fv_arr[:, i].ravel() for i in range(fv_arr.shape[1])]
    if n_groups == 1:
        return [fv_arr.ravel()]
    raise ValueError("feature_values shape does not match dataset groups")


def beeswarm(
    ax: Axes,
    dataset: ArrayLike | DataContainer,
    positions: DataKeyOrArray | None = None,
    labels: Sequence[str] | None = None,
    orientation: str | None = None,
    colors: ColorLike | ColorSequence | None = None,
    s: float = 22.0,
    width: float = 0.72,
    alpha: float = 0.85,
    seed: int = 0,
    *,
    levels: LevelsLike | None = None,
    orient: str | None = None,
    vertical: bool | None = None,
    ss: float | None = None,
    feature_values: Any = None,
    cmap: ColormapLike | None = None,
    norm: NormLike | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: bool | str | None = None,
    colorbar_kw: Mapping[str, Any] | None = None,
    sort: bool | None = None,
    max_display: int | None = None,
    zero_line: bool = False,
    edgecolor: ColorLike | ColorSequence | None = None,
    ec: ColorLike | ColorSequence | None = None,
    linewidth: float | None = None,
    lw: float | None = None,
    edgewidth: float | None = None,
    facecolor: ColorLike | ColorSequence | None = None,
    fc: ColorLike | ColorSequence | None = None,
    color: ColorLike | ColorSequence | None = None,
) -> Any:
    r"""Plot a deterministic Clarke-Eklund beeswarm or SHAP-style feature-colored beeswarm.

    Places every observation point without overlap along the perpendicular
    swarmed axis using a deterministic packing algorithm. When
    ``feature_values`` (or ``cmap`` with 2D input) is supplied, switches into
    SHAP-style continuous feature-value coloring and returns a
    :class:`~plotato.axes.Mappable`.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the beeswarm plot.
    dataset : 1D/2D array-like, sequence of 1D arrays, mapping, or DataFrame
        Sample distributions to swarm. Accepts a 1D vector, a sequence of 1D
        arrays, a 2D array ``(n_samples, n_groups)``, a dict ``{label: vals}``,
        or a DataFrame.
    positions : 1D array-like, 2D levels array, or None, optional
        Explicit group center coordinates (or a 2D array of per-sample grouping
        levels matching ``dataset``).
    labels : sequence of str or None, optional
        Category tick labels (inferred from dict keys or DataFrame columns when
        omitted).
    orientation : {'vertical', 'horizontal', 'v', 'h'} or None, optional
        Swarm axis orientation. Defaults to horizontal in SHAP mode and
        vertical otherwise.
    colors : str, sequence of str, or Cycle, optional
        Per-group color palette (used when not in continuous SHAP colormap mode).
    s : float, default 22.0
        Marker area in points squared (overridden by ``ss`` when set).
    width : float, default 0.72
        Maximum swarm band width in category-axis units.
    alpha : float, default 0.85
        Marker opacity in ``[0, 1]``.
    seed : int, default 0
        Deterministic tie-breaking seed for symmetric swarm placement.
    levels : array-like or None, optional
        Explicit grouping level values aligned with ``dataset`` entries.
    orient : str or None, optional
        Seaborn-style alias for ``orientation``.
    vertical : bool or None, optional
        Explicit boolean orientation flag (``True`` for vertical, ``False`` for
        horizontal).
    ss : float or None, optional
        Alias overriding ``s`` (marker area in points squared).
    feature_values : 1D/2D array-like, sequence, mapping, or DataFrame, optional
        Secondary numeric feature values matching ``dataset`` shape used to
        color markers continuously via ``cmap`` (SHAP summary beeswarm mode).
    cmap : str or Colormap or None, optional
        Colormap used to map ``feature_values`` (or values in 2D SHAP mode).
    norm : Normalize, str, or None, optional
        Color normalizer applied to ``feature_values``.
    vmin : float or None, optional
        Lower color-mapping bound for ``feature_values``.
    vmax : float or None, optional
        Upper color-mapping bound for ``feature_values``.
    colorbar : bool, str, or None, optional
        Whether to attach a colorbar in SHAP/colormapped mode (or a location
        string like ``'r'``).
    colorbar_kw : mapping of str to Any, optional
        Keyword arguments forwarded to ``ax.colorbar()``.
    sort : bool or None, optional
        If ``True``, sort features by descending mean absolute value (default
        ``True`` in SHAP mode).
    max_display : int or None, optional
        Maximum number of top groups/features to display after sorting.
    zero_line : bool, default False
        If ``True``, draw a dashed reference line at value ``0.0``.
    edgecolor : str or None, optional
        Marker outline color (overridden by ``ec`` when provided).
    ec : str or None, optional
        Short alias overriding ``edgecolor`` for marker outlines when set.
    linewidth : float or None, optional
        Marker outline stroke width in points (used when ``edgewidth`` is
        ``None``).
    lw : float or None, optional
        Short alias for ``linewidth``.
    edgewidth : float or None, optional
        Explicit marker outline stroke width in points.
    facecolor : str or sequence of str or None, optional
        Alias for ``colors`` used when ``colors`` is ``None``.
    fc : str or sequence of str or None, optional
        Short alias for ``facecolor`` specifying fill color(s) when set.
    color : str or sequence of str or None, optional
        Fallback fill color or sequence when ``colors`` and ``facecolor`` are
        omitted.

    Returns
    -------
    Axes or Mappable
        Returns a :class:`~plotato.axes.Mappable` when feature-colormapped
        (SHAP mode), otherwise returns ``ax``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(10)
    >>> assays = {
    ...     "Control": rng.normal(12.0, 1.8, size=45),
    ...     "Dose 10 uM": rng.normal(16.5, 2.2, size=45),
    ...     "Dose 50 uM": rng.normal(21.0, 2.5, size=45),
    ... }
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
    >>> plt.extra_plots.beeswarm(ax, assays, s=24.0, alpha=0.88)
    >>> ax.format(ylabel="Activity ($A$, U/mL)", title="Enzyme Activity Beeswarm")
    >>> fig.save("beeswarm_enzyme_activity.svg")
    """
    eff_s = float(ss) if ss is not None else float(s)
    eff_colors = (
        colors
        if colors is not None
        else (facecolor if facecolor is not None else (fc if fc is not None else color))
    )
    eff_ec = edgecolor if ec is None else ec
    raw_ew = (
        edgewidth
        if edgewidth is not None
        else (linewidth if linewidth is not None else lw)
    )
    eff_ew = (
        float(raw_ew) if raw_ew is not None else (0.6 if eff_ec is not None else 0.0)
    )

    groups, auto_labels = _normalize_groups(dataset)
    if labels is None:
        labels = auto_labels
    n_groups = len(groups)
    if n_groups == 0:
        return ax

    is_2d_input = (isinstance(dataset, np.ndarray) and dataset.ndim == 2) or (
        hasattr(dataset, "columns") and hasattr(dataset, "to_numpy")
    )
    shap_mode = feature_values is not None or (
        is_2d_input and (cmap is not None or colorbar is not None)
    )

    fv_groups: list[np.ndarray] | None = None
    if shap_mode:
        if feature_values is not None:
            fv_groups = _normalize_feature_groups(feature_values, n_groups)
            if len(fv_groups) != n_groups:
                raise ValueError(
                    f"feature_values group count ({len(fv_groups)}) != dataset group count ({n_groups})"
                )
        else:
            fv_groups = [g.copy() for g in groups]

    # Resolve positional `positions` vs `levels` (either as kwarg or 2nd positional arg).
    raw_levels: Any = levels
    pos_arg: Any = None
    if levels is not None:
        pos_arg = positions
    elif positions is not None:
        pos_arr = np.asarray(positions)
        if (
            is_2d_input
            and pos_arr.ndim == 2
            and pos_arr.shape == np.asarray(dataset).shape
        ):
            raw_levels = positions
        elif (
            pos_arr.ndim == 1
            and n_groups == 1
            and pos_arr.size == groups[0].size
            and pos_arr.size != 1
        ):
            raw_levels = positions
        else:
            pos_arg = positions

    has_explicit_positions = (raw_levels is not None) or (pos_arg is not None)

    if raw_levels is not None:
        lvl_arr = np.asarray(raw_levels, dtype=np.float64)
        if (
            is_2d_input
            and lvl_arr.ndim == 2
            and lvl_arr.shape == np.asarray(dataset).shape
        ):
            # Check if each column has a constant finite level (standard UltraPlot 2D levels array).
            col_levels: list[float] = []
            uniform_cols = True
            for j in range(lvl_arr.shape[1]):
                col_fin = lvl_arr[:, j][np.isfinite(lvl_arr[:, j])]
                uniq = np.unique(col_fin)
                if uniq.size == 1:
                    col_levels.append(float(uniq[0]))
                else:
                    uniform_cols = False
                    break
            if uniform_cols and len(col_levels) == n_groups:
                pos_raw = col_levels
            else:
                flat_d = np.concatenate(groups)
                flat_l = (
                    lvl_arr.T.ravel()
                    if lvl_arr.shape[1] == n_groups
                    else lvl_arr.ravel()
                )
                uniq_lvls = np.unique(flat_l[np.isfinite(flat_l)])
                groups = [flat_d[flat_l == u] for u in uniq_lvls]
                if fv_groups is not None:
                    flat_fv = np.concatenate(fv_groups)
                    fv_groups = [flat_fv[flat_l == u] for u in uniq_lvls]
                n_groups = len(groups)
                pos_raw = [float(u) for u in uniq_lvls]
        elif (
            lvl_arr.ndim == 1
            and lvl_arr.size == n_groups
            and not (n_groups == 1 and groups[0].size > 1)
        ):
            pos_raw = [float(v) for v in lvl_arr]
        else:
            flat_d = np.concatenate(groups)
            flat_l = lvl_arr.ravel()
            if flat_l.size != flat_d.size:
                raise ValueError(
                    f"levels size ({flat_l.size}) != dataset size ({flat_d.size})"
                )
            uniq_lvls = np.unique(flat_l[np.isfinite(flat_l)])
            groups = [flat_d[flat_l == u] for u in uniq_lvls]
            if fv_groups is not None:
                flat_fv = np.concatenate(fv_groups)
                fv_groups = [flat_fv[flat_l == u] for u in uniq_lvls]
            n_groups = len(groups)
            pos_raw = [float(u) for u in uniq_lvls]
    elif pos_arg is not None:
        pos_raw = [float(p) for p in pos_arg]
    else:
        pos_raw = [float(i) for i in range(n_groups)]

    if len(pos_raw) != n_groups:
        raise ValueError(
            f"positions length ({len(pos_raw)}) != number of groups ({n_groups})"
        )

    # Sort / limit features in SHAP mode
    if shap_mode:
        eff_sort = (not has_explicit_positions) if sort is None else bool(sort)
        indices = list(range(n_groups))
        if eff_sort:

            def _importance(idx: int) -> float:
                arr = groups[idx]
                fin = arr[np.isfinite(arr)]
                return float(np.mean(np.abs(fin))) if fin.size > 0 else 0.0

            indices.sort(key=_importance)
        if (
            max_display is not None
            and int(max_display) > 0
            and len(indices) > int(max_display)
        ):
            indices = indices[-int(max_display) :]
        groups = [groups[i] for i in indices]
        if fv_groups is not None:
            fv_groups = [fv_groups[i] for i in indices]
        if labels is not None:
            lbl_src = list(labels)
            labels = [
                str(lbl_src[i]) if i < len(lbl_src) else f"Feature {i}" for i in indices
            ]
        elif is_2d_input and not has_explicit_positions:
            labels = [f"Feature {i}" for i in indices]
        pos_list = (
            [pos_raw[i] for i in indices]
            if has_explicit_positions
            else [float(i) for i in range(len(groups))]
        )
        n_groups = len(groups)
    else:
        pos_list = pos_raw

    finite_masks = [np.isfinite(g) for g in groups]
    finite_all = [g[m] for g, m in zip(groups, finite_masks)]
    non_empty = [g for g in finite_all if g.size > 0]
    if not non_empty:
        return ax

    g_min = min(float(np.min(g)) for g in non_empty)
    g_max = max(float(np.max(g)) for g in non_empty)
    val_span = max(1e-6, g_max - g_min)

    if orientation is not None:
        eff_orient = str(orientation)
    elif orient is not None:
        eff_orient = str(orient)
    elif vertical is not None:
        eff_orient = "v" if vertical else "h"
    else:
        eff_orient = "h"
    is_horiz = eff_orient.strip().lower().startswith("h")
    half_w = max(0.05, 0.5 * float(width))

    # Collision radii in (swarm_offset, data_value) coordinates.
    d_frac = max(0.015, min(0.085, math.sqrt(max(1.0, eff_s)) / 155.0))
    ry = d_frac * val_span * 1.15
    if len(pos_list) > 1:
        pos_span = max(1e-6, max(pos_list) - min(pos_list))
        rx_unit = pos_span / max(1, n_groups - 1)
    else:
        rx_unit = 1.0
    rx = min(half_w * 0.45, max(0.015, d_frac * rx_unit * max(1.3, 0.42 * n_groups)))

    if shap_mode and zero_line and is_horiz and g_min < 0.0 < g_max:
        ax.axvline(0.0, color="#9CA3AF", linewidth=0.9, linestyle="--", alpha=0.8)

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    palette = _pick_colors(n_groups, colors=eff_colors)

    eff_vmin: float = 0.0
    eff_vmax: float = 1.0
    eff_vmin: float = 0.0
    eff_vmax: float = 1.0
    raw_fv_list: list[np.ndarray] = []
    if shap_mode and fv_groups is not None:
        for g_idx, (m, fv_raw) in enumerate(zip(finite_masks, fv_groups)):
            fv_sub = (
                fv_raw[m]
                if fv_raw.size == m.size
                else np.resize(fv_raw, int(np.count_nonzero(m)))
            )
            raw_fv_list.append(fv_sub)

        fin_parts = [f[np.isfinite(f)] for f in raw_fv_list if np.any(np.isfinite(f))]
        all_fin = np.concatenate(fin_parts) if fin_parts else np.array([0.0, 1.0])
        eff_vmin = float(vmin) if vmin is not None else float(np.min(all_fin))
        eff_vmax = float(vmax) if vmax is not None else float(np.max(all_fin))
        if eff_vmax <= eff_vmin:
            eff_vmax = eff_vmin + 1.0

    base_seed = int(seed) & ((1 << 64) - 1)

    for g_idx, (vals, pos, col) in enumerate(zip(finite_all, pos_list, palette)):
        if vals.size == 0:
            continue
        order = np.argsort(vals, kind="mergesort")
        sorted_vals = vals[order]

        placed_off = np.asarray(
            _native.compute_beeswarm_offsets_elliptical(
                np.ascontiguousarray(sorted_vals, dtype=np.float64),
                float(half_w),
                float(rx),
                float(ry),
                (base_seed + g_idx) & ((1 << 64) - 1),
            ),
            dtype=np.float64,
        )

        xs_g = sorted_vals if is_horiz else (pos + placed_off)
        ys_g = (pos + placed_off) if is_horiz else sorted_vals

        if shap_mode and fv_groups is not None:
            fv_sorted = raw_fv_list[g_idx][order]
            c_vals = np.where(
                np.isfinite(fv_sorted), fv_sorted, 0.5 * (eff_vmin + eff_vmax)
            )
            all_x.append(xs_g)
            all_y.append(ys_g)
            all_c.append(c_vals)
        else:
            lbl = (
                str(labels[g_idx])
                if (labels is not None and g_idx < len(labels))
                else None
            )
            ax.scatter(
                xs_g,
                ys_g,
                s=eff_s,
                color=col,
                alpha=float(alpha),
                edgecolor=eff_ec,
                edgewidth=eff_ew,
                label=lbl,
            )

    if labels is not None:
        lbl_list = [str(l) for l in labels]
        if is_horiz:
            ax.format(yticks=pos_list, yticklabels=lbl_list)
        else:
            ax.format(xticks=pos_list, xticklabels=lbl_list)

    if shap_mode and all_x:
        eff_cmap = cmap if cmap is not None else "BuRd"
        fx = np.concatenate(all_x)
        fy = np.concatenate(all_y)
        fc = np.concatenate(all_c)
        eff_norm = norm
        eff_levels: list[float] | None = None
        if (
            eff_norm is None
            and vmin is None
            and vmax is None
            and eff_vmin < 0.0 < eff_vmax
        ):
            # UltraPlot default diverging auto-discretization for feature-value beeswarm (`BuRd`).
            abs_max = max(abs(eff_vmin), abs(eff_vmax))
            eff_vmin = -abs_max
            eff_vmax = abs_max
            eff_levels = np.linspace(eff_vmin, eff_vmax, 11).tolist()
        mappable = ax.scatter(
            fx,
            fy,
            s=eff_s,
            c=fc,
            cmap=eff_cmap,
            norm=eff_norm,
            levels=eff_levels,
            vmin=eff_vmin,
            vmax=eff_vmax,
            alpha=float(alpha),
            edgecolor=eff_ec,
            edgewidth=eff_ew,
        )
        want_cb = (
            (True if isinstance(colorbar, str) else bool(colorbar))
            if colorbar is not None
            else (colorbar_kw is not None)
        )
        if want_cb:
            cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
            if isinstance(colorbar, str):
                cb_kw.setdefault("loc", colorbar)
            if "title" in cb_kw:
                title_val = cb_kw.pop("title")
                if "label" not in cb_kw:
                    cb_kw["label"] = title_val
            if "label" not in cb_kw:
                cb_kw["label"] = (
                    "Feature value" if feature_values is not None else "Value"
                )
            ax.colorbar(mappable, **cb_kw)
        return mappable

    return ax
