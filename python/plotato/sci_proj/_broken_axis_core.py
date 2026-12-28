"""Core state, coordinate splitting, and limit tracking for :class:`BrokenAxes`."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any
from .._typing import CycleLike

import numpy as np

from .._bridge import axes_bridge
from .._plotato import compute_segment_ratios_py, split_xy_segments
from .._axes_helpers import _to_float_array
from ..axes import Axes, Mappable
from ..data import to_numeric_or_categorical
from ..figure import AxesGrid, Figure
from ._broken_axis_grid import _map_frac_span_to_segments
from ._broken_axis_segments import AxisSegment, _resolve_figure_cycle_colors


class _BrokenAxesCore:
    """Base implementation providing state, grid indexing, and limit sync."""

    def __init__(
        self,
        fig: Figure,
        axs: AxesGrid,
        *,
        xlims: Sequence[AxisSegment] | None = None,
        ylims: Sequence[AxisSegment] | None = None,
        diagonal_slash_size: float = 0.015,
        tilt: float | None = None,
        owned_slashes: Mapping[int, Sequence[dict[str, object]]] | None = None,
        host_ax: Axes | None = None,
        x_ratios: Sequence[float] | None = None,
        y_ratios: Sequence[float] | None = None,
        col_widths: Sequence[float] | None = None,
        row_heights: Sequence[float] | None = None,
    ) -> None:
        self.fig = fig
        self.axs = axs
        self._host_ax = host_ax
        self.xlims: tuple[AxisSegment, ...] | None = (
            tuple(xlims) if xlims is not None else None
        )
        self.ylims: tuple[AxisSegment, ...] | None = (
            tuple(ylims) if ylims is not None else None
        )
        self._diagonal_slash_size = float(diagonal_slash_size)
        self._tilt: float | None = float(tilt) if tilt is not None else None
        self._owned_slashes: dict[int, list[dict[str, object]]] = (
            {int(aid): list(anns) for aid, anns in owned_slashes.items()}
            if owned_slashes is not None
            else {ax._id: [] for ax in axs.flat}
        )
        self._nrows, self._ncols = axs.shape
        self._x_tuples = [s.to_rust_tuple() for s in self.xlims] if self.xlims else None
        self._y_tuples = [s.to_rust_tuple() for s in self.ylims] if self.ylims else None
        self._x_ratios = (
            [float(r) for r in x_ratios]
            if x_ratios is not None
            else (
                list(compute_segment_ratios_py(self._x_tuples))
                if self._x_tuples
                else [1.0] * self._ncols
            )
        )
        self._y_ratios = (
            [float(r) for r in y_ratios]
            if y_ratios is not None
            else (
                list(compute_segment_ratios_py(self._y_tuples))
                if self._y_tuples
                else [1.0] * self._nrows
            )
        )
        self._col_widths = (
            [float(w) for w in col_widths]
            if col_widths is not None
            else list(self._x_ratios)
        )
        self._row_heights = (
            [float(h) for h in row_heights]
            if row_heights is not None
            else list(self._y_ratios)
        )
        self._cycle_colors = _resolve_figure_cycle_colors(fig)
        self._cycle_idx = 0
        self._last_mappable: Mappable | None = None
        self._user_unbroken_xmin: float | None = None
        self._user_unbroken_xmax: float | None = None
        self._user_unbroken_ymin: float | None = None
        self._user_unbroken_ymax: float | None = None
        self._unbroken_x_bounds: list[float] | None = None
        self._unbroken_y_bounds: list[float] | None = None
        self._unbroken_x_pos_bounds: list[float] | None = None
        self._unbroken_y_pos_bounds: list[float] | None = None
        self._unbroken_xscale: str = "linear"
        self._unbroken_yscale: str = "linear"

    @property
    def host_ax(self) -> Axes | None:
        """Parent host :class:`Axes` when embedded via :func:`broken_axes_in_axes`, else ``None``."""
        return self._host_ax

    @property
    def shape(self) -> tuple[int, int]:
        """Grid dimensions ``(nrows, ncols)`` of the underlying broken-axis sub-axes."""
        return (self._nrows, self._ncols)

    def _record_unbroken_values(
        self,
        x_vals: np.ndarray | Sequence[float] | None = None,
        y_vals: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        if self.xlims is None and x_vals is not None:
            arr = np.asarray(x_vals, dtype=np.float64).ravel()
            fin = arr[np.isfinite(arr)]
            if fin.size:
                lo, hi = float(np.min(fin)), float(np.max(fin))
                if self._unbroken_x_bounds is None:
                    self._unbroken_x_bounds = [lo, hi]
                else:
                    self._unbroken_x_bounds[0] = min(self._unbroken_x_bounds[0], lo)
                    self._unbroken_x_bounds[1] = max(self._unbroken_x_bounds[1], hi)
                pos = fin[fin > 0.0]
                if pos.size:
                    plo, phi = float(np.min(pos)), float(np.max(pos))
                    if self._unbroken_x_pos_bounds is None:
                        self._unbroken_x_pos_bounds = [plo, phi]
                    else:
                        self._unbroken_x_pos_bounds[0] = min(
                            self._unbroken_x_pos_bounds[0], plo
                        )
                        self._unbroken_x_pos_bounds[1] = max(
                            self._unbroken_x_pos_bounds[1], phi
                        )
        if self.ylims is None and y_vals is not None:
            arr = np.asarray(y_vals, dtype=np.float64).ravel()
            fin = arr[np.isfinite(arr)]
            if fin.size:
                lo, hi = float(np.min(fin)), float(np.max(fin))
                if self._unbroken_y_bounds is None:
                    self._unbroken_y_bounds = [lo, hi]
                else:
                    self._unbroken_y_bounds[0] = min(self._unbroken_y_bounds[0], lo)
                    self._unbroken_y_bounds[1] = max(self._unbroken_y_bounds[1], hi)
                pos = fin[fin > 0.0]
                if pos.size:
                    plo, phi = float(np.min(pos)), float(np.max(pos))
                    if self._unbroken_y_pos_bounds is None:
                        self._unbroken_y_pos_bounds = [plo, phi]
                    else:
                        self._unbroken_y_pos_bounds[0] = min(
                            self._unbroken_y_pos_bounds[0], plo
                        )
                        self._unbroken_y_pos_bounds[1] = max(
                            self._unbroken_y_pos_bounds[1], phi
                        )

    def _sync_unbroken_limits(self) -> None:
        specs = (
            (
                "x",
                self.xlims,
                self._user_unbroken_xmin,
                self._user_unbroken_xmax,
                self._unbroken_x_bounds,
                self._unbroken_x_pos_bounds,
                self._unbroken_xscale,
            ),
            (
                "y",
                self.ylims,
                self._user_unbroken_ymin,
                self._user_unbroken_ymax,
                self._unbroken_y_bounds,
                self._unbroken_y_pos_bounds,
                self._unbroken_yscale,
            ),
        )
        for axis, segs, user_min, user_max, bounds, pos_bounds, scale in specs:
            if segs is not None:
                continue
            if user_min is not None and user_max is not None:
                continue
            is_partial = (user_min is not None) ^ (user_max is not None)
            if self._host_ax is None and not is_partial:
                continue
            if scale == "log":
                if pos_bounds is None:
                    continue
                b_lo, b_hi = pos_bounds
                if b_lo == b_hi:
                    auto_lo, auto_hi = b_lo / 2.0, b_hi * 2.0
                else:
                    l0, l1 = math.log10(b_lo), math.log10(b_hi)
                    pad = 0.05 * (l1 - l0)
                    auto_lo, auto_hi = 10.0 ** (l0 - pad), 10.0 ** (l1 + pad)
            else:
                if bounds is None:
                    continue
                b_lo, b_hi = bounds
                if b_lo == b_hi:
                    auto_lo, auto_hi = b_lo - 0.5, b_hi + 0.5
                else:
                    pad = 0.05 * (b_hi - b_lo)
                    auto_lo, auto_hi = b_lo - pad, b_hi + pad
            lo = user_min if user_min is not None else auto_lo
            hi = user_max if user_max is not None else auto_hi
            if lo == hi:
                if user_min is not None:
                    hi = lo + (abs(lo) * 0.5 if lo != 0.0 else 1.0)
                else:
                    lo = hi - (abs(hi) * 0.5 if hi != 0.0 else 1.0)
            lim = (lo, hi)
            lim_key = f"{axis}lim"
            for ax in self.axs.flat:
                axes_bridge(ax).format(**{lim_key: lim})
                ax._format_meta[lim_key] = lim

    def __len__(self) -> int:
        return len(self.axs)

    def __iter__(self) -> Iterator[Axes]:
        return iter(self.axs)

    def __getitem__(self, key: Any) -> Axes | AxesGrid:
        return self.axs[key]

    def __repr__(self) -> str:
        return f"BrokenAxes(shape={self.shape}, xlims={self.xlims!r}, ylims={self.ylims!r})"

    def _next_cycle_color(self) -> str:
        if not self._cycle_colors:
            self._cycle_colors = _resolve_figure_cycle_colors(self.fig)
        col = self._cycle_colors[self._cycle_idx % len(self._cycle_colors)]
        self._cycle_idx += 1
        return col

    def _resolve_call_cycle(
        self,
        cycle: CycleLike | None = None,
        cycle_kw: dict[str, object] | None = None,
        *,
        n_items: int = 1,
    ) -> list[dict[str, Any]] | None:
        if cycle is None and not cycle_kw:
            return None
        entries = self.axs[0, 0]._resolve_call_cycle_entries(
            cycle, cycle_kw, n_items=n_items
        )
        return entries[0] if entries is not None else None

    def _split_xy_grid(
        self, x_arr: np.ndarray, y_arr: np.ndarray
    ) -> list[list[tuple[np.ndarray, np.ndarray]]]:
        empty = np.empty(0, dtype=np.float64)
        grid = [
            [(empty, empty) for _ in range(self._ncols)] for _ in range(self._nrows)
        ]
        if x_arr.size == 0 or y_arr.size == 0:
            return grid
        col_streams = (
            [
                (np.asarray(sx, dtype=np.float64), np.asarray(sy, dtype=np.float64))
                for sx, sy in split_xy_segments(x_arr, y_arr, self._x_tuples)
            ]
            if self._x_tuples is not None
            else [(x_arr, y_arr)]
        )
        if self._y_tuples is not None:
            for c, (cx, cy) in enumerate(col_streams):
                if cx.size:
                    for r, (sy, sx) in enumerate(
                        split_xy_segments(cy, cx, self._y_tuples)
                    ):
                        grid[r][c] = (
                            np.asarray(sx, dtype=np.float64),
                            np.asarray(sy, dtype=np.float64),
                        )
        else:
            for c, pair in enumerate(col_streams):
                grid[0][c] = pair
        return grid

    def _filter_points_mask(
        self, x_arr: np.ndarray, y_arr: np.ndarray, row: int, col: int
    ) -> np.ndarray:
        mask = np.isfinite(x_arr) & np.isfinite(y_arr)
        if self.xlims is not None:
            lo, hi = self.xlims[col].bounds
            mask &= (x_arr >= lo) & (x_arr <= hi)
        if self.ylims is not None:
            lo, hi = self.ylims[row].bounds
            mask &= (y_arr >= lo) & (y_arr <= hi)
        return mask

    def _sync_axis_types(
        self, x_cats: list[str] | None, y_cats: list[str] | None, x_dt: bool, y_dt: bool
    ) -> None:
        if x_cats is not None or y_cats is not None or x_dt or y_dt:
            for ax in self.axs.flat:
                ax._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

    def _coerce_xy_pair(
        self, gx: Any, gy: Any, *, name: str, auto_x: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        if gy is None or (not auto_x and gx is None):
            raise ValueError(
                f"{name}() requires {'y data' if auto_x else 'both x and y data'}"
            )
        if isinstance(gy, np.ma.MaskedArray):
            gy = np.ma.filled(gy, np.nan)
        if isinstance(gx, np.ma.MaskedArray):
            gx = np.ma.filled(gx, np.nan)
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._sync_axis_types(x_cats, y_cats, x_dt, y_dt)
        x_f, y_f = _to_float_array(x_num).ravel(), _to_float_array(y_num).ravel()
        if x_f.size != y_f.size:
            raise ValueError(
                f"x ({x_f.size}) and y ({y_f.size}) must have the same length"
            )
        return x_f, y_f

    def _spans(self, axis: str, lo: float, hi: float) -> list[tuple[int, float, float]]:
        if axis == "x":
            if float(lo) <= 0.0 and float(hi) >= 1.0:
                return [(c, 0.0, 1.0) for c in range(self._ncols)]
            return _map_frac_span_to_segments(float(lo), float(hi), self._x_ratios)
        if float(lo) <= 0.0 and float(hi) >= 1.0:
            return [(r, 0.0, 1.0) for r in range(self._nrows)]
        bottom_up = _map_frac_span_to_segments(
            float(lo), float(hi), list(reversed(self._y_ratios))
        )
        return [(self._nrows - 1 - rev_r, a, b) for rev_r, a, b in bottom_up]
