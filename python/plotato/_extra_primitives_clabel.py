"""Bar label and contour label plotting helpers for Plotato."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING

from ._typing import ArrayLike, ColorLike, ColorSequence, LevelsLike

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._bridge import axes_bridge
from ._extra_bio_geo import _emit_curved_text_item, _find_axes_display_scale
from ._extra_helpers import _is_color_sequence
from .axes import Mappable
from .data import to_numeric_or_categorical

_LOGGER = logging.getLogger("plotato")


def _format_bar_value(val: float, fmt: object) -> str:
    clean = 0.0 if abs(val) < 1e-12 else float(val)
    if fmt is None:
        from .tickers import SimpleFormatter

        return SimpleFormatter(precision=2, zerotrim=True)(clean)
    if isinstance(fmt, Mapping):
        if val in fmt:
            return str(fmt[val])
        if clean in fmt:
            return str(fmt[clean])
        for k, v in fmt.items():
            if isinstance(k, bool):
                continue
            if isinstance(k, (int, float, np.number)):
                kf = float(k)
            elif isinstance(k, str):
                try:
                    kf = float(k)
                except ValueError as exc:
                    _LOGGER.debug("Ignoring non-numeric fmt key %r: %s", k, exc)
                    continue
            else:
                continue
            if math.isclose(kf, clean, rel_tol=1e-6, abs_tol=1e-9):
                return str(v)
        from .tickers import SimpleFormatter

        return SimpleFormatter(precision=2, zerotrim=True)(clean)
    if callable(fmt):
        return str(fmt(clean))
    if isinstance(fmt, str):
        if "{" in fmt and "}" in fmt:
            return fmt.format(clean, x=clean)
        if "%" in fmt:
            return fmt % clean
        return format(clean, fmt)
    raise TypeError(
        f"fmt must be None, str, mapping, or callable, got {type(fmt).__name__}"
    )


def bar_label(
    ax: Axes,
    xs: ArrayLike,
    heights: ArrayLike,
    *,
    fmt: object = None,
    padding: float | None = None,
    fontsize: float = 7.5,
    color: str | None = None,
    horizontal: bool = False,
) -> Any:
    r"""Place formatted numeric value labels just outside each vertical or horizontal bar.

    Annotates bar centers ``xs`` and heights ``heights`` with clean formatted
    value strings offset outward from each bar tip (handling both positive and
    negative bars).

    Parameters
    ----------
    ax : Axes
        Target Plotato axes containing the plotted bars.
    xs : 1D array-like
        Bar center positions along the category axis (x for vertical bars, y
        for horizontal bars).
    heights : 1D array-like
        Bar lengths/heights corresponding to each position in ``xs``.
    fmt : str, callable, or None, optional
        Value formatter: a Python format string (``'{:.1f}'`` or ``'%.1f'``), a
        callable ``(val) -> str``, or ``None`` for adaptive compact formatting.
    padding : float or None, optional
        Gap in typographic points between each bar tip and its label text
        (matching Matplotlib's ``Axes.bar_label``). Automatically scaled when
        ``None``.
    fontsize : float, default 7.5
        Font size in points for bar annotations.
    color : str or None, optional
        Text color string; defaults to dark ink ``'#22252A'``.
    horizontal : bool, default False
        Set ``True`` when annotating horizontal bars created by ``ax.barh()``.

    Returns
    -------
    Axes
        The target axes containing the rendered bar value annotations.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> methods = ["SVD", "QR", "LU", "Cholesky", "FFT"]
    >>> xpos = np.arange(len(methods), dtype=float)
    >>> gflops = np.array([48.2, 61.5, 74.0, 92.8, 118.4])
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> ax.bar(xpos, gflops, color="#0f766e")
    >>> plt.extra_plots.bar_label(ax, xpos, gflops, fmt="{:.1f}", fontsize=8.0)
    >>> ax.format(xticks=xpos, xticklabels=methods, ylabel="Throughput ($R$, GFLOP/s)")
    >>> fig.save("bar_label_throughput.svg")
    """
    pos_num, _, _ = to_numeric_or_categorical(xs)
    pos_arr = np.asarray(pos_num, dtype=np.float64).ravel()
    h_arr = np.asarray(heights, dtype=np.float64).ravel()
    if pos_arr.size != h_arr.size:
        raise ValueError(
            f"bar_label() xs length ({pos_arr.size}) != heights length ({h_arr.size})"
        )
    if pos_arr.size == 0:
        return ax

    finite_h = h_arr[np.isfinite(h_arr)]
    if finite_h.size == 0:
        return ax
    max_abs = float(np.max(np.abs(finite_h)))
    span = max(float(np.ptp(finite_h)), 0.5 * max_abs)
    if span <= 1e-12:
        span = max(1.0, max_abs)
    from ._annotate_helpers_coords import _get_axes_scale_and_inversion
    from ._annotate_helpers_sync import _register_blended_annotation_record

    xscale, yscale, _, _ = _get_axes_scale_and_inversion(ax)
    val_scale = xscale if horizontal else yscale
    if isinstance(val_scale, str):
        is_log_val = val_scale.strip().lower() in ("log", "symlog", "logit", "logicle")
    elif isinstance(val_scale, Mapping):
        is_log_val = any(
            str(k).strip().lower() in ("log", "symlog", "logit", "logicle")
            for k in val_scale
        )
    else:
        is_log_val = False

    # Pad value axis limit FIRST (when not user-fixed and linear) so autoscaled bounds settle
    min_h = float(np.min(finite_h))
    max_h = float(np.max(finite_h))
    if not is_log_val:
        if horizontal:
            if not getattr(ax, "_user_xlim", False):
                cur_lo = min(0.0, min_h)
                cur_hi = max(0.0, max_h)
                pad_lo = cur_lo - (0.18 * span if min_h < 0.0 else 0.0)
                pad_hi = cur_hi + (0.18 * span if max_h > 0.0 else 0.0)
                if pad_hi > pad_lo:
                    axes_bridge(ax).format(xlim=(pad_lo, pad_hi))
        else:
            if not getattr(ax, "_user_ylim", False):
                cur_lo = min(0.0, min_h)
                cur_hi = max(0.0, max_h)
                pad_lo = cur_lo - (0.15 * span if min_h < 0.0 else 0.0)
                pad_hi = cur_hi + (0.15 * span if max_h > 0.0 else 0.0)
                if pad_hi > pad_lo:
                    axes_bridge(ax).format(ylim=(pad_lo, pad_hi))

    if padding is None:
        offset = (0.03 if horizontal else 0.055) * span
        pad_pt: float | None = None
    else:
        pad_pt = float(padding)
        offset = 0.0
    txt_col = str(color) if color is not None else "#22252A"
    fs = float(fontsize)

    for p_i, h_i in zip(pos_arr, h_arr):
        pf, hf = float(p_i), float(h_i)
        if not (math.isfinite(pf) and math.isfinite(hf)):
            continue
        lbl = _format_bar_value(hf, fmt)
        sign = 1.0 if hf >= 0.0 else -1.0
        if horizontal:
            proxy = ax.text(
                hf + sign * offset,
                pf,
                lbl,
                fontsize=fs,
                color=txt_col,
                ha="left" if sign > 0.0 else "right",
                va="center",
            )
            if pad_pt is not None and proxy._bind_ann_idx is not None:
                rec: dict[str, object] = {
                    "owner_handle": getattr(ax, "_handle", None),
                    "kind": "offset_points",
                    "ann_idx": proxy._bind_ann_idx,
                    "ref_x": hf,
                    "ref_y": pf,
                    "raw_x": sign * pad_pt,
                    "raw_y": pf,
                    "x_coord": "offset points",
                    "y_coord": "data",
                    "layout_key": None,
                }
                proxy._bind_blended_record = rec
                _register_blended_annotation_record(ax, rec)
        else:
            proxy = ax.text(
                pf,
                hf + sign * offset,
                lbl,
                fontsize=fs,
                color=txt_col,
                ha="center",
                va="bottom" if sign > 0.0 else "top",
            )
            if pad_pt is not None and proxy._bind_ann_idx is not None:
                rec = {
                    "owner_handle": getattr(ax, "_handle", None),
                    "kind": "offset_points",
                    "ann_idx": proxy._bind_ann_idx,
                    "ref_x": pf,
                    "ref_y": hf,
                    "raw_x": pf,
                    "raw_y": sign * pad_pt,
                    "x_coord": "data",
                    "y_coord": "offset points",
                    "layout_key": None,
                }
                proxy._bind_blended_record = rec
                _register_blended_annotation_record(ax, rec)
    return ax


# ---------------------------------------------------------------------------
# 6. Scientific Annotations, Geometry & Signal / Spectral Plots
# ---------------------------------------------------------------------------


def _find_axes_series_in_json(ax: Axes | _AxesMixinHost) -> list[dict[str, Any]]:
    from ._spec_tree import find_axes_spec

    try:
        spec = axes_bridge(ax).spec_dict()
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to read axes spec_dict for contour labels: %s", exc)
        return []
    entry = find_axes_spec(spec, int(ax._id))
    return list(entry.get("series", ())) if entry is not None else []


def _contour_polylines(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_2d: np.ndarray,
    level: float,
) -> list[np.ndarray]:
    """Extract stitched isoline polylines at `level` via Marching Squares."""
    nrows, ncols = z_2d.shape
    if nrows < 2 or ncols < 2:
        return []
    if x_grid.ndim == 1 and y_grid.ndim == 1:
        x_2d, y_2d = np.meshgrid(x_grid, y_grid)
    else:
        x_2d, y_2d = x_grid, y_grid

    def _interp(
        p1: tuple[float, float], p2: tuple[float, float], v1: float, v2: float
    ) -> tuple[float, float]:
        dv = v2 - v1
        t = (level - v1) / dv if abs(dv) > 1e-15 else 0.5
        t = max(0.0, min(1.0, t))
        return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))

    # Edge table for Marching Squares cases 0..15 (edges 0=bottom, 1=right, 2=top, 3=left)
    case_edges: dict[int, list[tuple[int, int]]] = {
        1: [(3, 0)],
        2: [(0, 1)],
        3: [(3, 1)],
        4: [(1, 2)],
        6: [(0, 2)],
        7: [(3, 2)],
        8: [(2, 3)],
        9: [(2, 0)],
        11: [(2, 1)],
        12: [(1, 3)],
        13: [(1, 0)],
        14: [(0, 3)],
    }

    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for r in range(nrows - 1):
        for c in range(ncols - 1):
            p_bl = (float(x_2d[r, c]), float(y_2d[r, c]))
            p_br = (float(x_2d[r, c + 1]), float(y_2d[r, c + 1]))
            p_tr = (float(x_2d[r + 1, c + 1]), float(y_2d[r + 1, c + 1]))
            p_tl = (float(x_2d[r + 1, c]), float(y_2d[r + 1, c]))
            z0 = float(z_2d[r, c])
            z1 = float(z_2d[r, c + 1])
            z2 = float(z_2d[r + 1, c + 1])
            z3 = float(z_2d[r + 1, c])
            if not (
                math.isfinite(z0)
                and math.isfinite(z1)
                and math.isfinite(z2)
                and math.isfinite(z3)
            ):
                continue
            mask = (
                (1 if z0 >= level else 0)
                | (2 if z1 >= level else 0)
                | (4 if z2 >= level else 0)
                | (8 if z3 >= level else 0)
            )
            if mask == 0 or mask == 15:
                continue

            edge_pts: dict[int, tuple[float, float]] = {}

            def _ept(edge_id: int) -> tuple[float, float]:
                if edge_id not in edge_pts:
                    if edge_id == 0:
                        edge_pts[0] = _interp(p_bl, p_br, z0, z1)
                    elif edge_id == 1:
                        edge_pts[1] = _interp(p_br, p_tr, z1, z2)
                    elif edge_id == 2:
                        edge_pts[2] = _interp(p_tr, p_tl, z2, z3)
                    else:
                        edge_pts[3] = _interp(p_tl, p_bl, z3, z0)
                return edge_pts[edge_id]

            if mask == 5:
                avg = 0.25 * (z0 + z1 + z2 + z3)
                pairs = [(3, 2), (0, 1)] if avg >= level else [(3, 0), (1, 2)]
            elif mask == 10:
                avg = 0.25 * (z0 + z1 + z2 + z3)
                pairs = [(0, 3), (1, 2)] if avg >= level else [(0, 1), (2, 3)]
            else:
                pairs = case_edges[mask]

            for ea, eb in pairs:
                pa, pb = _ept(ea), _ept(eb)
                if math.hypot(pb[0] - pa[0], pb[1] - pa[1]) > 1e-12:
                    segments.append((pa, pb))

    if not segments:
        return []

    def _key(pt: tuple[float, float]) -> tuple[int, int]:
        return (int(round(pt[0] * 1e7)), int(round(pt[1] * 1e7)))

    adj: dict[tuple[int, int], list[int]] = {}
    for idx, (pa, pb) in enumerate(segments):
        adj.setdefault(_key(pa), []).append(idx)
        adj.setdefault(_key(pb), []).append(idx)

    used = [False] * len(segments)
    polylines: list[np.ndarray] = []

    for start_idx in range(len(segments)):
        if used[start_idx]:
            continue
        used[start_idx] = True
        pa, pb = segments[start_idx]
        chain = [pa, pb]

        # Extend forward
        while True:
            k_end = _key(chain[-1])
            nxt = next((si for si in adj.get(k_end, ()) if not used[si]), None)
            if nxt is None:
                break
            used[nxt] = True
            sa, sb = segments[nxt]
            chain.append(sb if _key(sa) == k_end else sa)

        # Extend backward
        while True:
            k_start = _key(chain[0])
            prv = next((si for si in adj.get(k_start, ()) if not used[si]), None)
            if prv is None:
                break
            used[prv] = True
            sa, sb = segments[prv]
            chain.insert(0, sb if _key(sa) == k_start else sa)

        if len(chain) >= 2:
            polylines.append(np.asarray(chain, dtype=np.float64))

    return polylines


_NAMED_FONT_SIZES: dict[str, float] = {
    "xx-small": 5.5,
    "x-small": 6.5,
    "small": 7.5,
    "medium": 8.5,
    "large": 9.5,
    "x-large": 11.0,
    "xx-large": 13.0,
}


def _coerce_fontsize_pt(val: Any, default: float = 7.5) -> float:
    if val is None:
        return float(default)
    if isinstance(val, str):
        key = val.strip().lower()
        if key in _NAMED_FONT_SIZES:
            return _NAMED_FONT_SIZES[key]
        try:
            return float(key)
        except ValueError:
            return float(default)
    return float(val)


def clabel(
    ax: Axes,
    cs_or_data: Any = None,
    *,
    levels: LevelsLike | None = None,
    fmt: object = None,
    fontsize: float | str = 7.5,
    size: float | str | None = None,
    colors: ColorLike | ColorSequence | None = None,
    color: ColorLike | ColorSequence | None = None,
    inline: bool = True,
    inline_spacing: float = 5.0,
    border: bool | None = None,
    manual: bool | Sequence[Sequence[float]] = False,
) -> Any:
    r"""Place crisp haloed inline contour labels along computed contour isolines.

    Traces isolines on a contour mappable or ``(X, Y, Z)`` tuple and places
    readable level annotations along interior segments with an optional
    contrasting halo border.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes containing the contour plot.
    cs_or_data : Mappable, tuple of (X, Y, Z), or None, optional
        Contour mappable returned by ``ax.contour()`` / ``ax.contourf()``, an
        explicit ``(X, Y, Z)`` tuple of grid arrays, or ``None`` to label the
        most recent contour mappable on ``ax``.
    levels : sequence of float or None, optional
        Subset of contour level values to annotate; defaults to all levels on
        the contour mappable.
    fmt : str, mapping, callable, or None, optional
        Label formatter: a format string (e.g. ``'{:.1f}'`` or ``'%.2f'``), a
        dict mapping contour level values to label strings, a callable
        ``(level) -> str``, or ``None`` for compact numeric display.
    fontsize : float or str, default 7.5
        Font size in points or named size string (e.g. ``'small'``).
    size : float or str or None, optional
        Alias overriding ``fontsize`` when provided.
    colors : str or sequence of str or None, optional
        Text color or per-level color sequence; defaults to ``color`` or dark
        ink.
    color : str or None, optional
        Single text color string used when ``colors`` is ``None``.
    inline : bool, default True
        Whether to draw a clearing background halo mask around each inline
        contour label (rather than splitting underlying contour geometry);
        ignored when ``border`` is set explicitly.
    inline_spacing : float, default 5.0
        Clearance padding in points controlling both the inline halo margin
        around each label and minimum separation between candidate labels.
    border : bool or None, optional
        Whether to draw a crisp background halo around each contour label for
        legibility over contour lines and fills. Defaults to ``bool(inline)``.
    manual : bool or sequence of (float, float), default False
        Optional sequence of ``(x, y)`` data coordinates specifying manual
        label locations; each coordinate snaps to the nearest contour isoline.

    Returns
    -------
    Axes
        The target axes containing the rendered contour labels.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(-3.0, 3.0, 48)
    >>> y = np.linspace(-3.0, 3.0, 48)
    >>> X, Y = np.meshgrid(x, y)
    >>> Z = np.exp(-0.4 * (X ** 2 + Y ** 2)) * np.cos(X)
    >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
    >>> cs = ax.contour(X, Y, Z, levels=7, cmap="viridis")
    >>> plt.extra_plots.clabel(ax, cs, fmt="{:.2f}", fontsize=7.5)
    >>> ax.format(xlabel="Position ($x$, m)", ylabel="Position ($y$, m)")
    >>> fig.save("clabel_potential.svg")
    """
    eff_fontsize = _coerce_fontsize_pt(
        size if size is not None else fontsize, default=7.5
    )
    eff_spacing = float(inline_spacing)
    if not math.isfinite(eff_spacing) or eff_spacing < 0.0:
        raise ValueError(
            f"inline_spacing must be finite and non-negative, got {inline_spacing!r}"
        )
    eff_border = bool(inline) if border is None else bool(border)
    eff_halo_pt = eff_spacing * 0.48
    if colors is None and color is not None:
        colors = color
    x_1d: np.ndarray | None = None
    y_1d: np.ndarray | None = None
    z_2d: np.ndarray | None = None
    inferred_levels: list[float] | None = None

    if cs_or_data is None or isinstance(cs_or_data, Mappable):
        series_list = _find_axes_series_in_json(ax)
        contour_dicts = [
            s["Contour"]
            for s in series_list
            if isinstance(s, Mapping) and "Contour" in s
        ]
        if not contour_dicts:
            tri_data = getattr(cs_or_data, "_tricontour_data", None) or getattr(
                ax, "_last_tricontour_data", None
            )
            if isinstance(tri_data, Mapping):
                tx = np.asarray(tri_data["x"], dtype=np.float64).ravel()
                ty = np.asarray(tri_data["y"], dtype=np.float64).ravel()
                tz = np.asarray(tri_data["z"], dtype=np.float64).ravel()
                tri_lvls = levels if levels is not None else tri_data.get("levels")
                if tri_lvls is not None and tx.size > 0:
                    lvl_seq = [
                        float(v) for v in np.asarray(tri_lvls, dtype=np.float64).ravel()
                    ]
                    lbl_col = colors if isinstance(colors, str) else "#111111"
                    for lvl in lvl_seq:
                        idx_near = int(np.argmin(np.abs(tz - lvl)))
                        if np.isfinite(tx[idx_near]) and np.isfinite(ty[idx_near]):
                            txt = _format_bar_value(lvl, fmt)
                            ax.text(
                                float(tx[idx_near]),
                                float(ty[idx_near]),
                                str(txt),
                                fontsize=eff_fontsize,
                                color=lbl_col,
                                ha="center",
                                va="center",
                                border=eff_border,
                                borderwidth=eff_halo_pt,
                            )
                return ax
            raise ValueError(
                "clabel() found no contour series on axes; pass cs_or_data=(X, Y, Z) or call contour() first"
            )
        chosen = contour_dicts[-1]
        if isinstance(cs_or_data, Mappable) and cs_or_data.levels is not None:
            for cd in reversed(contour_dicts):
                if cd.get("levels") == cs_or_data.levels:
                    chosen = cd
                    break
        nrows = int(chosen["nrows"])
        ncols = int(chosen["ncols"])
        x_raw = np.asarray(chosen["x"], dtype=np.float64).ravel()
        y_raw = np.asarray(chosen["y"], dtype=np.float64).ravel()
        z_2d = np.asarray(chosen["z"], dtype=np.float64).reshape(nrows, ncols)
        x_1d = x_raw.reshape(nrows, ncols) if x_raw.size == nrows * ncols else x_raw
        y_1d = y_raw.reshape(nrows, ncols) if y_raw.size == nrows * ncols else y_raw
        raw_lvl = chosen.get("levels")
        if raw_lvl is not None:
            inferred_levels = [float(v) for v in raw_lvl]
    elif isinstance(cs_or_data, Mapping):
        x_raw = np.asarray(cs_or_data["x"], dtype=np.float64)
        y_raw = np.asarray(cs_or_data["y"], dtype=np.float64)
        z_2d = np.asarray(cs_or_data["z"], dtype=np.float64)
        x_1d = x_raw if x_raw.ndim == 2 else x_raw.ravel()
        y_1d = y_raw if y_raw.ndim == 2 else y_raw.ravel()
        if "levels" in cs_or_data and cs_or_data["levels"] is not None:
            inferred_levels = [float(v) for v in cs_or_data["levels"]]
    elif (
        isinstance(cs_or_data, (tuple, list))
        and len(cs_or_data) in (3, 4)
        and not isinstance(cs_or_data[0], (int, float, np.number))
    ):
        x_raw = np.asarray(cs_or_data[0], dtype=np.float64)
        y_raw = np.asarray(cs_or_data[1], dtype=np.float64)
        z_2d = np.asarray(cs_or_data[2], dtype=np.float64)
        x_1d = x_raw if x_raw.ndim == 2 else x_raw.ravel()
        y_1d = y_raw if y_raw.ndim == 2 else y_raw.ravel()
        if len(cs_or_data) == 4 and cs_or_data[3] is not None:
            inferred_levels = [
                float(v) for v in np.asarray(cs_or_data[3], dtype=np.float64).ravel()
            ]
    else:
        z_2d = np.asarray(cs_or_data, dtype=np.float64)
        if z_2d.ndim != 2:
            raise ValueError(
                f"clabel() expected 2D array or (X, Y, Z), got {z_2d.ndim}D"
            )
        x_1d = np.arange(z_2d.shape[1], dtype=np.float64)
        y_1d = np.arange(z_2d.shape[0], dtype=np.float64)

    assert x_1d is not None and y_1d is not None and z_2d is not None
    x_ok = (x_1d.ndim == 1 and x_1d.size == z_2d.shape[1]) or (x_1d.shape == z_2d.shape)
    y_ok = (y_1d.ndim == 1 and y_1d.size == z_2d.shape[0]) or (y_1d.shape == z_2d.shape)
    if not (x_ok and y_ok):
        raise ValueError("clabel() grid coordinates do not match Z shape")

    finite_z = z_2d[np.isfinite(z_2d)]
    if finite_z.size == 0:
        return ax
    zmin, zmax = float(np.min(finite_z)), float(np.max(finite_z))

    if levels is not None:
        if isinstance(levels, (int, np.integer)):
            lvl_list = np.linspace(zmin, zmax, max(1, int(levels)) + 2)[1:-1].tolist()
        else:
            lvl_list = [float(v) for v in np.asarray(levels, dtype=np.float64).ravel()]
    elif inferred_levels is not None:
        lvl_list = inferred_levels
    else:
        lvl_list = np.linspace(zmin, zmax, 7)[1:-1].tolist()

    sx, sy = _find_axes_display_scale(ax, x_1d, y_1d)
    x_span = max(1e-12, float(np.max(x_1d) - np.min(x_1d)))
    y_span = max(1e-12, float(np.max(y_1d) - np.min(y_1d)))
    min_sep = max(0.06, 0.015 * eff_spacing) * math.hypot(x_span, y_span)

    placed_pts: list[tuple[float, float]] = []
    color_seq: list[str] | None = None
    fixed_color: str | None = None
    if isinstance(colors, str):
        fixed_color = colors
    elif _is_color_sequence(colors):
        color_seq = [str(c) for c in colors]

    if not isinstance(manual, bool) and manual is not None:
        all_candidates: list[tuple[int, float, np.ndarray]] = []
        for idx, lvl in enumerate(lvl_list):
            for poly in _contour_polylines(x_1d, y_1d, z_2d, float(lvl)):
                if poly.shape[0] >= 2:
                    all_candidates.append((idx, float(lvl), poly))
        for pt_raw in manual:
            if len(pt_raw) < 2 or not all_candidates:
                continue
            mx, my = float(pt_raw[0]), float(pt_raw[1])
            best_dist = float("inf")
            best_hit: tuple[int, float, float, float, float] | None = None
            for idx, lvl, poly in all_candidates:
                for si in range(poly.shape[0] - 1):
                    x0, y0 = float(poly[si, 0]), float(poly[si, 1])
                    x1, y1 = float(poly[si + 1, 0]), float(poly[si + 1, 1])
                    vx, vy = (x1 - x0) * sx, (y1 - y0) * sy
                    wx, wy = (mx - x0) * sx, (my - y0) * sy
                    seg_d2 = vx * vx + vy * vy
                    t = (
                        max(0.0, min(1.0, (wx * vx + wy * vy) / seg_d2))
                        if seg_d2 > 1e-18
                        else 0.0
                    )
                    cx, cy = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                    dist = math.hypot((cx - mx) * sx, (cy - my) * sy)
                    if dist < best_dist:
                        best_dist = dist
                        ang = math.degrees(math.atan2(-vy, vx))
                        if ang > 90.0:
                            ang -= 180.0
                        elif ang < -90.0:
                            ang += 180.0
                        best_hit = (idx, lvl, cx, cy, ang)
            if best_hit is not None:
                h_idx, h_lvl, h_px, h_py, h_ang = best_hit
                lbl_str = _format_bar_value(h_lvl, fmt)
                if fixed_color is not None:
                    col = fixed_color
                elif color_seq is not None and color_seq:
                    col = color_seq[h_idx % len(color_seq)]
                else:
                    col = "#1E2025"
                _emit_curved_text_item(
                    ax,
                    h_px,
                    h_py,
                    lbl_str,
                    eff_fontsize,
                    col,
                    h_ang,
                    eff_border,
                    "#FFFFFF",
                    eff_halo_pt,
                )
        return ax

    for idx, lvl in enumerate(lvl_list):
        polylines = _contour_polylines(x_1d, y_1d, z_2d, float(lvl))
        if not polylines:
            continue
        # Sort longest polylines first
        polylines.sort(
            key=lambda p: float(np.sum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])))),
            reverse=True,
        )

        chosen_poly = polylines[0]
        if chosen_poly.shape[0] < 2:
            continue

        seg_lens = np.hypot(np.diff(chosen_poly[:, 0]), np.diff(chosen_poly[:, 1]))
        total_len = float(np.sum(seg_lens))
        if total_len < 0.03 * math.hypot(x_span, y_span):
            continue

        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        # Pick midpoint along arc length, shifted slightly if too close to previous labels
        best_frac = 0.5
        for cand_f in (0.5, 0.35, 0.65, 0.25, 0.75):
            target_s = cand_f * total_len
            seg_i = int(np.searchsorted(cum, target_s, side="right")) - 1
            seg_i = max(0, min(chosen_poly.shape[0] - 2, seg_i))
            denom_s = max(1e-12, float(seg_lens[seg_i]))
            u = (target_s - float(cum[seg_i])) / denom_s
            cand_x = float(
                chosen_poly[seg_i, 0]
                + u * (chosen_poly[seg_i + 1, 0] - chosen_poly[seg_i, 0])
            )
            cand_y = float(
                chosen_poly[seg_i, 1]
                + u * (chosen_poly[seg_i + 1, 1] - chosen_poly[seg_i, 1])
            )
            if all(
                math.hypot(cand_x - px, cand_y - py) >= min_sep for px, py in placed_pts
            ):
                best_frac = cand_f
                break

        target_s = best_frac * total_len
        seg_i = int(np.searchsorted(cum, target_s, side="right")) - 1
        seg_i = max(0, min(chosen_poly.shape[0] - 2, seg_i))
        denom_s = max(1e-12, float(seg_lens[seg_i]))
        u = (target_s - float(cum[seg_i])) / denom_s
        px = float(
            chosen_poly[seg_i, 0]
            + u * (chosen_poly[seg_i + 1, 0] - chosen_poly[seg_i, 0])
        )
        py = float(
            chosen_poly[seg_i, 1]
            + u * (chosen_poly[seg_i + 1, 1] - chosen_poly[seg_i, 1])
        )

        dx = float(chosen_poly[seg_i + 1, 0] - chosen_poly[seg_i, 0]) * sx
        dy = float(chosen_poly[seg_i + 1, 1] - chosen_poly[seg_i, 1]) * sy
        ang = math.degrees(math.atan2(-dy, dx))
        if ang > 90.0:
            ang -= 180.0
        elif ang < -90.0:
            ang += 180.0

        lbl_str = _format_bar_value(float(lvl), fmt)
        if fixed_color is not None:
            col = fixed_color
        elif color_seq is not None and color_seq:
            col = color_seq[idx % len(color_seq)]
        else:
            col = "#1E2025"

        _emit_curved_text_item(
            ax,
            px,
            py,
            lbl_str,
            eff_fontsize,
            col,
            ang,
            eff_border,
            "#FFFFFF",
            eff_halo_pt,
        )
        placed_pts.append((px, py))

    return ax
