"""Color-mapped parametric curve plotting helpers for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    ColormapLike,
    LevelsLike,
    NormLike,
)

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from .colors import Colormap
from .rc import rc


def _resolve_color_mapping(
    values: LevelsLike,
    *,
    cmap: ColormapLike | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    norm: NormLike | None = None,
    levels: LevelsLike | None = None,
    discrete: bool | None = None,
    robust: bool | float | Sequence[float] = False,
    symmetric: bool = False,
    vcenter: float | None = None,
) -> tuple[Colormap, float, float, Any, Any, list[float] | None]:
    """Resolve colormap, bounds, norm, Rust-safe norm, and discrete level edges."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]

    if finite.size == 0:
        dmin, dmax = 0.0, 1.0
    elif robust is not False and robust is not None:
        if robust is True:
            p_lo, p_hi = 2.0, 98.0
        elif (
            isinstance(robust, Sequence)
            and not isinstance(robust, (str, bytes))
            and len(robust) == 2
        ):
            p_lo, p_hi = float(robust[0]), float(robust[1])
        elif isinstance(robust, (int, float, np.number)):
            r = float(robust)
            p_lo, p_hi = (100.0 - r, r) if r > 50.0 else (r, 100.0 - r)
        else:
            r = float(np.asarray(robust, dtype=np.float64).ravel()[0])
            p_lo, p_hi = (100.0 - r, r) if r > 50.0 else (r, 100.0 - r)
        dmin, dmax = (float(v) for v in np.percentile(finite, [p_lo, p_hi]))
    else:
        dmin, dmax = float(np.min(finite)), float(np.max(finite))

    eff_norm = norm
    if eff_norm is not None and isinstance(
        eff_norm, (str, tuple, Sequence, np.ndarray)
    ):
        from .scales import Norm as _resolve_norm

        eff_norm = _resolve_norm(eff_norm)

    eff_vmin = float(vmin) if vmin is not None else dmin
    eff_vmax = float(vmax) if vmax is not None else dmax
    if eff_norm is not None:
        norm_vmin = getattr(eff_norm, "vmin", None)
        if vmin is None and norm_vmin is not None:
            eff_vmin = float(norm_vmin)
        norm_vmax = getattr(eff_norm, "vmax", None)
        if vmax is None and norm_vmax is not None:
            eff_vmax = float(norm_vmax)

    if symmetric:
        vc = 0.0 if vcenter is None else float(vcenter)
        half = max(abs(eff_vmin - vc), abs(eff_vmax - vc))
        if vmin is None:
            eff_vmin = vc - half
        if vmax is None:
            eff_vmax = vc + half

    if vcenter is not None and eff_norm is None:
        from .norms import TwoSlopeNorm

        eff_norm = TwoSlopeNorm(vcenter=float(vcenter), vmin=eff_vmin, vmax=eff_vmax)

    resolved_levels: list[float] | None = None
    if levels is not None:
        if isinstance(levels, (int, np.integer)):
            n_lvl = max(2, int(levels))
            resolved_levels = [
                float(v) for v in np.linspace(eff_vmin, eff_vmax, n_lvl + 1)
            ]
        else:
            lvl_arr = np.asarray(levels, dtype=np.float64).ravel()
            lvl_arr = lvl_arr[np.isfinite(lvl_arr)]
            if lvl_arr.size >= 2:
                resolved_levels = lvl_arr.tolist()
                assert resolved_levels is not None
                if vmin is None:
                    eff_vmin = float(resolved_levels[0])
                if vmax is None:
                    eff_vmax = float(resolved_levels[-1])
    elif eff_norm is not None and getattr(eff_norm, "boundaries", None) is not None:
        b_list = [float(b) for b in getattr(eff_norm, "boundaries")]
        if len(b_list) >= 2:
            resolved_levels = b_list
    elif discrete is True:
        resolved_levels = [float(v) for v in np.linspace(eff_vmin, eff_vmax, 11)]

    if resolved_levels is not None and discrete is not False:
        if eff_norm is None:
            from .scales import DiscreteNorm

            eff_norm = DiscreteNorm(resolved_levels)
        elif not hasattr(eff_norm, "boundaries") and (
            discrete is True or levels is not None
        ):
            from .scales import DiscreteNorm

            eff_norm = DiscreteNorm(resolved_levels, norm=eff_norm)

    # Ensure Rust axes primitives never fail on DivergingNorm dict serialization
    ax_norm = eff_norm
    if eff_norm is not None and getattr(eff_norm, "kind", None) == "diverging":
        from .norms import TwoSlopeNorm

        vc = float(getattr(eff_norm, "vcenter", 0.0))
        if getattr(eff_norm, "fair", True):
            half = max(abs(eff_vmin - vc), abs(eff_vmax - vc))
            if vmin is None:
                eff_vmin = vc - half
            if vmax is None:
                eff_vmax = vc + half
        ax_norm = TwoSlopeNorm(vcenter=vc, vmin=eff_vmin, vmax=eff_vmax)

    cm = (
        cmap
        if isinstance(cmap, Colormap)
        else Colormap(cmap if cmap is not None else rc["cmap"])
    )
    return cm, eff_vmin, eff_vmax, eff_norm, ax_norm, resolved_levels


def _eval_norm_array(
    vals: np.ndarray, lo: float, hi: float, norm: NormLike | None
) -> np.ndarray:
    """Evaluate scalar or array `vals` into `[0, 1]` using `norm` and bounds `(lo, hi)`."""
    arr = np.asarray(vals, dtype=np.float64)
    if norm is None:
        span = hi - lo if hi > lo else 1.0
        return np.clip((arr - lo) / span, 0.0, 1.0)

    kind = getattr(norm, "kind", None)
    if kind == "log":
        pos_lo = lo if lo > 0.0 else 1e-12
        pos_hi = hi if hi > pos_lo else pos_lo * 10.0
        l_lo = np.log10(pos_lo)
        l_hi = np.log10(pos_hi)
        span = l_hi - l_lo if l_hi > l_lo else 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            safe = np.where(arr > 0.0, arr, pos_lo)
            return np.clip((np.log10(safe) - l_lo) / span, 0.0, 1.0)
    if kind in ("twoslope", "diverging"):
        vc = float(getattr(norm, "vcenter", 0.0))
        if kind == "diverging" and getattr(norm, "fair", True):
            half = max(abs(vc - lo), abs(hi - vc))
            if half <= 0.0:
                return np.full_like(arr, 0.5)
            return np.clip(0.5 + (arr - vc) / (2.0 * half), 0.0, 1.0)
        below = np.full_like(arr, 0.5) if vc <= lo else 0.5 * (arr - lo) / (vc - lo)
        above = (
            np.full_like(arr, 0.5) if hi <= vc else 0.5 + 0.5 * (arr - vc) / (hi - vc)
        )
        return np.clip(np.where(arr <= vc, below, above), 0.0, 1.0)
    if (
        kind in ("boundary", "discrete")
        and getattr(norm, "boundaries", None) is not None
    ):
        if kind == "discrete" and callable(norm):
            return np.clip(np.asarray(norm(arr), dtype=np.float64), 0.0, 1.0)
        edges = np.asarray(getattr(norm, "boundaries"), dtype=np.float64)
        nbins = max(1, len(edges) - 1)
        idx = np.clip(np.searchsorted(edges, arr, side="right") - 1, 0, nbins - 1)
        return idx / float(max(1, nbins - 1)) if nbins > 1 else np.zeros_like(arr)
    if callable(norm):
        return np.clip(np.asarray(norm(arr), dtype=np.float64), 0.0, 1.0)

    span = hi - lo if hi > lo else 1.0
    return np.clip((arr - lo) / span, 0.0, 1.0)


def _build_colorbar_kw(
    colorbar_kw: Mapping[str, object] | None,
    *,
    label: str | None = None,
    extend: str | None = None,
    levels: list[float] | None = None,
    discrete: bool | None = None,
    norm: NormLike | None = None,
) -> dict[str, Any]:
    cb_kw: dict[str, object] = dict(colorbar_kw) if colorbar_kw is not None else {}
    if label is not None:
        cb_kw.setdefault("label", label)
    if extend is not None:
        cb_kw.setdefault("extend", extend)
    if levels is not None:
        cb_kw.setdefault("levels", levels)
    if discrete is not None:
        cb_kw.setdefault("discrete", discrete)
    if norm is not None:
        cb_kw.setdefault("norm", norm)
    return cb_kw


def parametric(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike | None = None,
    c: ColorLike | ColorSequence | None = None,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    linewidth: float | None = None,
    alpha: float = 1.0,
    label: str | None = None,
    n_bins: int = 96,
    *,
    lw: float | None = None,
    cmap_kw: Mapping[str, Any] | None = None,
    norm: NormLike | None = None,
    levels: LevelsLike | None = None,
    discrete: bool | None = None,
    robust: bool | float | Sequence[float] = False,
    symmetric: bool = False,
    vcenter: float | None = None,
    cbar: bool = False,
    colorbar: bool | str | None = None,
    colorbar_kw: Mapping[str, Any] | None = None,
) -> Any:
    r"""Plot a color-graded polyline colored by scalar or categorical values ``c``.

    Splits a 2D curve into color-mapped segments according to vertex values
    (midpoint-split so every vertex color is represented cleanly) or segment
    values, and returns a :class:`~plotato.axes.Mappable` suitable for
    colorbars.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to draw the parametric curve.
    x : array-like
        1D sequence of x-coordinates, or y-values when ``y`` is ``None`` (in
        which case ``x`` defaults to ``0, 1, ..., N - 1``). Must contain at
        least 2 elements.
    y : array-like or None, optional
        1D sequence of y-coordinates with the same length as ``x``. When
        ``None``, ``x`` is treated as y-values against integer indices.
    c : array-like of float or str, optional
        Coloring variable of length ``N`` (per-vertex) or ``N - 1``
        (per-segment). Accepts numeric arrays or sequences of categorical
        string labels; defaults to normalized cumulative arc length.
    cmap : str or Colormap or None, optional
        Colormap name or :class:`~plotato.colors.Colormap` instance mapping
        ``c`` to stroke colors. Defaults to ``rc["cmap"]``.
    vmin : float or None, optional
        Lower bound for scalar color normalization. Inferred from finite
        values of ``c`` when ``None``.
    vmax : float or None, optional
        Upper bound for scalar color normalization. Inferred from finite
        values of ``c`` when ``None``.
    linewidth : float or None, optional
        Polyline stroke width in points. Defaults to ``lw`` or ``2.0``.
    alpha : float, default 1.0
        Opacity of the rendered polyline segments in ``[0, 1]``.
    label : str or None, optional
        Legend label attached to the first plotted segment of the curve.
    n_bins : int, default 96
        Number of discrete color buckets used when discretizing continuous
        scalar values along the curve.
    lw : float or None, optional
        Alias for ``linewidth`` in points (used when ``linewidth`` is ``None``).
    cmap_kw : mapping of str to Any, optional
        Keyword arguments forwarded to :class:`~plotato.colors.Colormap`
        (such as ``left``, ``right``, or ``reverse``).
    norm : Normalize, str, or None, optional
        Color normalizer instance (e.g. ``LogNorm``, ``TwoSlopeNorm``) or
        normalizer name controlling how ``c`` maps onto ``[0, 1]``.
    levels : int or sequence of float, optional
        Explicit level count or monotonic bin edges for discrete color
        quantization along the trajectory.
    discrete : bool or None, optional
        Whether to use discrete binned colormap sampling instead of
        continuous interpolation.
    robust : bool, float, or sequence of float, default False
        Clip color limits to robust percentiles (2nd-98th when ``True``, or
        custom percentile bounds) to ignore outliers.
    symmetric : bool, default False
        If ``True``, center the color range symmetrically around ``0`` (or
        ``vcenter``).
    vcenter : float or None, optional
        Diverging midpoint value for asymmetric or centered two-slope color
        normalization.
    cbar : bool, default False
        If ``True``, automatically attach a colorbar for the returned
        mappable.
    colorbar : bool, str, or None, optional
        Overrides ``cbar`` when provided. Accepts ``True`` or a colorbar
        location string such as ``'r'``, ``'b'``, ``'l'``, or ``'t'``.
    colorbar_kw : mapping of str to Any, optional
        Extra keyword arguments forwarded to ``ax.colorbar()`` (for example
        ``{"label": "Time ($t$, s)"}``).

    Returns
    -------
    Mappable
        Color-mapping handle recording the resolved colormap, limits, levels,
        and norm for attaching colorbars.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 4.0 * np.pi, 240)
    >>> decay = np.exp(-0.12 * t)
    >>> x = decay * np.cos(t)
    >>> y = decay * np.sin(t)
    >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
    >>> m = plt.plot_types.parametric(
    ...     ax, x, y, c=t, cmap="viridis", linewidth=2.4, colorbar="r",
    ...     colorbar_kw={"label": "Phase time ($t$, s)"},
    ... )
    >>> ax.format(xlabel="Displacement ($x$)", ylabel="Velocity ($v$)", aspect="equal")
    >>> fig.save("parametric_damped_spiral.svg")
    """
    eff_lw = (
        float(linewidth)
        if linewidth is not None
        else (float(lw) if lw is not None else 2.0)
    )

    if y is None:
        y_arr = np.asarray(x, dtype=np.float64).ravel()
        x_arr = np.arange(y_arr.size, dtype=np.float64)
    else:
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(f"x length ({x_arr.size}) != y length ({y_arr.size})")
    if x_arr.size < 2:
        raise ValueError("parametric() requires at least 2 points")

    cat_labels: list[str] | None = None
    vertex_colored = True
    if c is None:
        ds = np.hypot(np.diff(x_arr), np.diff(y_arr))
        arc = np.concatenate([[0.0], np.cumsum(ds)])
        c_arr = arc / arc[-1] if arc[-1] > 0.0 else np.linspace(0.0, 1.0, x_arr.size)
    else:
        c_seq = (
            c.ravel().tolist()
            if isinstance(c, np.ndarray)
            else np.asarray(c, dtype=object).ravel().tolist()
        )
        if len(c_seq) > 0 and all(isinstance(v, str) for v in c_seq):
            cat_labels = [str(v) for v in c_seq]
            c_arr = np.arange(len(cat_labels), dtype=np.float64)
        else:
            c_arr = np.asarray(c, dtype=np.float64).ravel()
        if c_arr.size == x_arr.size - 1:
            vertex_colored = False
        elif c_arr.size != x_arr.size:
            raise ValueError(
                f"c length ({c_arr.size}) must match x/y length ({x_arr.size})"
            )

    eff_cmap = cmap
    if cmap_kw:
        base_cm = cmap if cmap is not None else rc["cmap"]
        eff_cmap = Colormap(base_cm, **dict(cmap_kw))

    cm, rmin, rmax, eff_norm, ax_norm, resolved_levels = _resolve_color_mapping(
        c_arr,
        cmap=eff_cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
        levels=levels,
        discrete=discrete,
        robust=robust,
        symmetric=symmetric,
        vcenter=vcenter,
    )

    if cat_labels is not None:
        bins = max(2, len(cat_labels))
        rmin = -0.5
        rmax = float(len(cat_labels) - 0.5)
    elif resolved_levels is not None and len(resolved_levels) >= 2:
        bins = max(2, len(resolved_levels) - 1)
    else:
        bins = max(2, int(cm.discrete) if cm.discrete is not None else int(n_bins))

    def _sample_bin_color(b_idx: int) -> str:
        # Use bin-center sampling for discrete/categorical colorbars so polyline colors match
        # each discrete colorbar band identically (UltraPlot `parametric` parity).
        if (
            cat_labels is not None
            or resolved_levels is not None
            or cm.discrete is not None
        ):
            t = (float(b_idx) + 0.5) / float(bins)
        else:
            t = float(b_idx) / float(max(1, bins - 1))
        return cm.sample(t)

    if vertex_colored:
        # UltraPlot midpoint-split rendering: each vertex `i` owns `[mid(i-1, i), pt_i, mid(i, i+1)]`
        # so all N vertex colors appear on the curve and thick interior vertices form crisp miter joins.
        mx = 0.5 * (x_arr[:-1] + x_arr[1:])
        my = 0.5 * (y_arr[:-1] + y_arr[1:])
        valid_pt = np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(c_arr)
        safe_c = np.where(valid_pt, c_arr, rmin)
        if cat_labels is not None:
            v_bin = np.where(
                valid_pt,
                np.clip(np.rint(safe_c).astype(np.int64), 0, bins - 1),
                -1,
            )
        else:
            v_norm = _eval_norm_array(safe_c, rmin, rmax, eff_norm)
            v_bin = np.where(
                valid_pt,
                np.clip((v_norm * bins).astype(np.int64), 0, bins - 1),
                -1,
            )

        # Merge contiguous vertices sharing the same color bucket into one polyline.
        i = 0
        first = True
        n_pts = x_arr.size
        while i < n_pts:
            b = int(v_bin[i])
            if b < 0:
                i += 1
                continue
            j = i + 1
            while j < n_pts and int(v_bin[j]) == b:
                j += 1
            xs_piece: list[float] = []
            ys_piece: list[float] = []
            if i > 0 and bool(valid_pt[i - 1]):
                xs_piece.append(float(mx[i - 1]))
                ys_piece.append(float(my[i - 1]))
            for k in range(i, j):
                xs_piece.append(float(x_arr[k]))
                ys_piece.append(float(y_arr[k]))
            if j < n_pts and bool(valid_pt[j]):
                xs_piece.append(float(mx[j - 1]))
                ys_piece.append(float(my[j - 1]))
            if len(xs_piece) >= 2:
                ax.plot(
                    xs_piece,
                    ys_piece,
                    color=_sample_bin_color(b),
                    linewidth=eff_lw,
                    alpha=float(alpha),
                    label=label if first else None,
                )
                first = False
            i = j
    else:
        valid_seg = (
            np.isfinite(x_arr[:-1])
            & np.isfinite(x_arr[1:])
            & np.isfinite(y_arr[:-1])
            & np.isfinite(y_arr[1:])
            & np.isfinite(c_arr)
        )
        safe_seg = np.where(valid_seg, c_arr, rmin)
        if cat_labels is not None:
            seg_bin = np.where(
                valid_seg,
                np.clip(np.rint(safe_seg).astype(np.int64), 0, bins - 1),
                -1,
            )
        else:
            norm_vals = _eval_norm_array(safe_seg, rmin, rmax, eff_norm)
            seg_bin = np.where(
                valid_seg,
                np.clip((norm_vals * bins).astype(np.int64), 0, bins - 1),
                -1,
            )

        start = 0
        first = True
        while start < seg_bin.size:
            b = int(seg_bin[start])
            if b < 0:
                start += 1
                continue
            end = start + 1
            while end < seg_bin.size and int(seg_bin[end]) == b:
                end += 1
            ax.plot(
                x_arr[start : end + 1],
                y_arr[start : end + 1],
                color=_sample_bin_color(b),
                linewidth=eff_lw,
                alpha=float(alpha),
                label=label if first else None,
            )
            first = False
            start = end

    from .axes import Mappable

    cmap_name = (
        ax._register_cmap(cm) if hasattr(ax, "_register_cmap") else cm.to_plotato_name()
    )
    mappable = Mappable(
        cmap_name,
        rmin,
        rmax,
        ax._id,
        levels=resolved_levels,
        norm=eff_norm,
    )
    ax._last_mappable = mappable
    eff_cbar = (
        (True if isinstance(colorbar, str) else bool(colorbar))
        if colorbar is not None
        else bool(cbar)
    )
    if eff_cbar:
        cb_kw = _build_colorbar_kw(
            colorbar_kw,
            levels=resolved_levels,
            discrete=discrete,
            norm=None if (cat_labels is not None and norm is None) else ax_norm,
        )
        if isinstance(colorbar, str):
            cb_kw.setdefault("loc", colorbar)
        if cat_labels is not None:
            cb_kw.setdefault("values", np.arange(len(cat_labels), dtype=np.float64))
            cb_kw.setdefault("center_levels", True)
            cb_kw.setdefault("ticklabels", list(cat_labels))
        ax.colorbar(mappable, **cb_kw)
    return mappable
