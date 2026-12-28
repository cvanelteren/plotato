"""Shaded band (``fill_between``) plotting for :class:`BrokenAxes`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast
from .._typing import ArrayLike, NumericScalar
from .._typing import (
    ColorLike,
    ColorSequence,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LabelLike,
)

import numpy as np

from .._bridge import axes_bridge
from .._plotato import split_xy_segments
from .._axes_helpers import _coerce_single_color, _to_float_array
from ..axes import Axes
from ..colors import rgba_to_hex
from ..data import (
    extract_1d_values,
    extract_xy,
    finite_runs,
    split_negpos_runs,
    to_numeric_or_categorical,
)
from ._broken_axis_grid import _is_tabular_data_obj, _resolve_2d_labels
from ._broken_axis_refs import _BrokenAxesRefsMixin
from ._broken_axis_segments import _expand_step_runs, _hue_group_masks, _pop_alias
from ._common import first_not_none

if TYPE_CHECKING:
    from .broken_axis import BrokenAxes


class _BrokenAxesBandsMixin(_BrokenAxesRefsMixin):
    """Mixin providing :meth:`fill_between` on :class:`BrokenAxes`."""

    def fill_between(
        self,
        x: DataKeyOrArray | None = None,
        y1: NumericScalar | ArrayLike | None = None,
        y2: NumericScalar | ArrayLike = 0.0,
        *,
        where: ArrayLike | None = None,
        data: DataContainer | None = None,
        hue: DataKeyOrArray | None = None,
        by: DataKeyOrArray | None = None,
        color: ColorLike | ColorSequence | None = None,
        alpha: float | None = 0.35,
        step: str | None = None,
        label: LabelLike | None = None,
        zorder: int | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> BrokenAxes:
        """Fill shaded bands between ``(x, y1)`` and ``(x, y2)`` across broken segments.

        Parameters
        ----------
        x : array-like, str, DataFrame, or None, optional
            1D x-axis coordinates (or a column name in ``data``, or a tabular
            DataFrame when ``data`` is omitted).
        y1 : array-like, str, or None, optional
            1D first y-boundary curve (or column name in ``data``).
        y2 : float, array-like, or str, default 0.0
            Scalar baseline or 1D second y-boundary curve matching ``x`` (or
            column name in ``data``).
        where : array-like of bool, str, or None, optional
            Optional boolean mask restricting filled intervals to where
            ``where`` is ``True``.
        data : DataFrame, Mapping, or None, optional
            Optional tabular dataset used to resolve string column names.
        hue : array-like, str, or None, optional
            Optional categorical grouping variable splitting bands by group.
        by : array-like, str, or None, optional
            Alias for ``hue`` accepting a 1D categorical array or column name
            in ``data`` to split shaded bands into distinct colored groups.
        color : str, tuple, or None, optional
            Fill color overriding the broken-axes color cycle.
        alpha : float or None, default 0.35
            Fill opacity in ``[0, 1]``.
        step : {'pre', 'post', 'mid'} or None, optional
            Optional step-function interpolation mode for band boundaries.
        label : str or None, optional
            Deduplicated legend label string (or sequence of labels for grouped
            bands) identifying the shaded region across all broken panels.
        zorder : int or None, optional
            Drawing order for the filled polygon(s).
        legend : bool, str, or None, optional
            When truthy, attach a unified legend via :meth:`legend`.
        legend_kw : dict or None, optional
            Additional keyword arguments forwarded to :meth:`legend`.
        **kwargs : Any
            Additional Plotato fill styling arguments (such as ``edgecolor``,
            ``edgewidth``, ``hatch``, ``negpos``, ``negcolor``, ``poscolor``,
            or ``stack``).

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 5.0, 50), np.linspace(25.0, 30.0, 50)])
        >>> mu = np.where(x < 10.0, 1.2 + 0.4 * np.sin(x), 0.6 + 0.25 * np.cos(x - 25.0))
        >>> sigma = 0.18 * np.ones_like(x)
        >>> bax = broken_axes(xlims=[(0.0, 5.0), (25.0, 30.0)], refwidth=4.6)
        >>> bax.fill_between(x, mu - sigma, mu + sigma, color="#0284c7", alpha=0.25, label="95% CI")
        >>> bax.plot(x, mu, color="#0284c7", linewidth=1.8, label="Mean")
        >>> bax.format(xlabel="Day ($t$, d)", ylabel="Concentration ($c$, mg/L)", legend="ur")
        >>> bax.save("broken_axes_fill_between.svg")
        """
        kw = dict(kwargs)
        if data is None and x is not None and _is_tabular_data_obj(x):
            data, x = cast("DataContainer | None", x), None

        eff_alpha = 0.35 if alpha is None else float(alpha)
        eff_ew = _pop_alias(kw, "edgewidth", "linewidth", "lw")
        eff_label = first_not_none(kw.pop("labels", None), label)
        edgecolor, hatch = kw.pop("edgecolor", None), kw.pop("hatch", None)
        negpos = bool(kw.pop("negpos", False))
        negcolor, poscolor = kw.pop("negcolor", None), kw.pop("poscolor", None)
        is_stacked = bool(kw.pop("stack", False) or kw.pop("stacked", False))
        colors = kw.pop("colors", None)
        call_entries = self._resolve_call_cycle(
            kw.pop("cycle", None), kw.pop("cycle_kw", None)
        )

        resolved_color: object = color
        if resolved_color is None:
            eff_fc = _pop_alias(kw, "facecolor", "fc")
            if (
                isinstance(eff_fc, (tuple, list))
                and len(eff_fc) in (3, 4)
                and all(isinstance(v, (int, float, np.number)) for v in eff_fc)
            ):
                rgb3 = (float(eff_fc[0]), float(eff_fc[1]), float(eff_fc[2]))
                resolved_color = rgba_to_hex(rgb3, include_alpha=False)
                if len(eff_fc) == 4:
                    eff_alpha = float(eff_fc[3])
            else:
                resolved_color = eff_fc
        else:
            resolved_color = _coerce_single_color(resolved_color)

        call_colors: list[str] | None = (
            [str(e["color"]) for e in call_entries if "color" in e]
            if call_entries is not None
            else (
                [colors]
                if isinstance(colors, str)
                else (
                    [str(v) for v in colors]
                    if isinstance(colors, Sequence)
                    else (
                        [str(v) for v in resolved_color]
                        if isinstance(resolved_color, (list, tuple))
                        else None
                    )
                )
            )
        )

        def _pick_color(idx: int) -> str:
            if isinstance(resolved_color, str):
                return resolved_color
            return (
                call_colors[idx % len(call_colors)]
                if call_colors
                else self._next_cycle_color()
            )

        def _emit_fill(
            ax: Axes,
            rx: np.ndarray,
            ry1: np.ndarray,
            ry2: np.ndarray,
            b_col: str | None,
            b_lbl: str | None,
        ) -> None:
            axes_bridge(ax).add_fill_between(
                rx,
                ry1,
                y2=ry2,
                color=b_col,
                alpha=eff_alpha,
                edgecolor=edgecolor,
                edgewidth=eff_ew,
                label=b_lbl,
                zorder=zorder,
                hatch=hatch,
            )

        def _emit_band(
            x_arr: np.ndarray,
            y1_arr: np.ndarray,
            y2_arr: np.ndarray,
            *,
            band_color: str | None,
            band_label: str | None,
            where_arr: object = None,
        ) -> None:
            if not (x_arr.size and y1_arr.size and y2_arr.size):
                return
            if not (x_arr.size == y1_arr.size == y2_arr.size):
                raise ValueError(
                    f"fill_between arrays must match in length, got x={x_arr.size}, y1={y1_arr.size}, y2={y2_arr.size}"
                )
            valid = np.isfinite(x_arr) & np.isfinite(y1_arr) & np.isfinite(y2_arr)
            if where_arr is not None:
                valid &= np.broadcast_to(np.asarray(where_arr, dtype=bool), x_arr.shape)
            empty = np.empty(0, dtype=np.float64)
            if not np.any(valid):
                if band_label is not None:
                    _emit_fill(
                        self.axs[0, 0], empty, empty, empty, band_color, band_label
                    )
                return

            if step is not None:
                xw, y1w, y2w = _expand_step_runs(
                    x_arr, y1_arr, y2_arr, valid=valid, mode=str(step), min_run=2
                )
            else:
                xw = np.where(valid, x_arr, np.nan)
                y1w = np.where(valid, y1_arr, np.nan)
                y2w = np.where(valid, y2_arr, np.nan)

            col_bands = (
                [
                    (
                        np.asarray(p1[0], dtype=np.float64),
                        np.asarray(p1[1], dtype=np.float64),
                        np.asarray(p2[1], dtype=np.float64),
                    )
                    for p1, p2 in zip(
                        split_xy_segments(xw, y1w, self._x_tuples),
                        split_xy_segments(xw, y2w, self._x_tuples),
                    )
                ]
                if self._x_tuples is not None
                else [(xw, y1w, y2w)]
            )

            labeled = False
            for c_idx, (bx, by1, by2) in enumerate(col_bands):
                if bx.size == 0:
                    continue
                for s_i, e_i in finite_runs(
                    np.isfinite(bx) & np.isfinite(by1) & np.isfinite(by2)
                ):
                    if e_i - s_i < 2:
                        continue
                    rx, ry1, ry2 = bx[s_i:e_i], by1[s_i:e_i], by2[s_i:e_i]
                    lo_v = float(np.min(np.minimum(ry1, ry2)))
                    hi_v = float(np.max(np.maximum(ry1, ry2)))
                    for r in range(self._nrows):
                        if self.ylims is not None:
                            y_lo, y_hi = self.ylims[r].bounds
                            if hi_v < y_lo or lo_v > y_hi:
                                continue
                        _emit_fill(
                            self.axs[r, c_idx],
                            rx,
                            ry1,
                            ry2,
                            band_color,
                            band_label if not labeled else None,
                        )
                        self._record_unbroken_values(rx, ry1)
                        self._record_unbroken_values(None, ry2)
                        labeled = True
            self._sync_unbroken_limits()
            if band_label is not None and not labeled:
                _emit_fill(self.axs[0, 0], empty, empty, empty, band_color, band_label)

        if hue is not None or by is not None:
            gx_all, gy1_all = extract_xy(data=data, x=x, y=y1)
            gy2_all: np.ndarray | None = None
            if isinstance(y2, str) and data is not None:
                _, raw_y2 = extract_xy(data=data, x=x, y=y2)
                if raw_y2 is not None:
                    gy2_all = _to_float_array(
                        to_numeric_or_categorical(raw_y2)[0]
                    ).ravel()
            elif not np.isscalar(y2):
                gy2_all = _to_float_array(to_numeric_or_categorical(y2)[0]).ravel()

            hue_arr = extract_1d_values(
                data=data, key_or_values=first_not_none(hue, by)
            )
            x_all_f: np.ndarray | None = None
            y1_all_f: np.ndarray | None = None
            x_cats = y1_cats = None
            x_dt = y1_dt = False
            if gx_all is not None:
                x_n, x_cats, x_dt = to_numeric_or_categorical(gx_all)
                x_all_f = _to_float_array(x_n).ravel()
            if gy1_all is not None:
                y1_n, y1_cats, y1_dt = to_numeric_or_categorical(gy1_all)
                y1_all_f = _to_float_array(y1_n).ravel()
            self._sync_axis_types(x_cats, y1_cats, x_dt, y1_dt)

            where_b = (
                np.broadcast_to(np.asarray(where, dtype=bool), (int(hue_arr.size),))
                if where is not None
                else None
            )
            for idx, (lvl, mask) in enumerate(_hue_group_masks(hue_arr)):
                n_m = int(mask.sum())
                sx = (
                    x_all_f[mask]
                    if x_all_f is not None
                    else np.arange(n_m, dtype=np.float64)
                )
                sy1 = (
                    y1_all_f[mask]
                    if y1_all_f is not None
                    else np.zeros(n_m, dtype=np.float64)
                )
                sy2 = (
                    gy2_all[mask]
                    if gy2_all is not None
                    else np.full(
                        sx.size, float(np.asarray(y2).item()), dtype=np.float64
                    )
                )
                _emit_band(
                    sx,
                    sy1,
                    sy2,
                    band_color=_pick_color(idx),
                    band_label=str(lvl),
                    where_arr=where_b[mask] if where_b is not None else None,
                )
            if legend:
                self.legend(**(legend_kw or {}))
            return cast("BrokenAxes", self)

        raw_y1 = y1
        if y1 is None and data is None:
            raw_y1 = x
            y_probe = np.asarray(raw_y1)
            x = np.arange(
                y_probe.shape[0] if y_probe.ndim >= 1 else 1, dtype=np.float64
            )

        if data is None and raw_y1 is not None and np.asarray(raw_y1).ndim == 2:
            y_2d = _to_float_array(raw_y1)
            x_num, x_cats, x_dt = to_numeric_or_categorical(x)
            self._sync_axis_types(x_cats, None, x_dt, False)
            mat = (
                y_2d
                if y_2d.shape[0] == x_num.size
                else (y_2d.T if y_2d.shape[1] == x_num.size else y_2d)
            )
            col_labels = _resolve_2d_labels(raw_y1, eff_label, mat.shape[1])
            base = (
                np.full(x_num.size, float(np.asarray(y2).item()), dtype=np.float64)
                if np.isscalar(y2)
                else np.broadcast_to(
                    _to_float_array(to_numeric_or_categorical(y2)[0]), (x_num.size,)
                ).copy()
            )
            cum, x_f = base.copy(), _to_float_array(x_num)
            for ci in range(mat.shape[1]):
                vals = mat[:, ci]
                if is_stacked:
                    y_lo, cum = cum.copy(), cum + vals
                    y_hi = cum.copy()
                else:
                    y_lo, y_hi = base, vals
                _emit_band(
                    x_f,
                    y_hi,
                    y_lo,
                    band_color=_pick_color(ci),
                    band_label=col_labels[ci] if ci < len(col_labels) else None,
                    where_arr=where,
                )
            if legend:
                self.legend(**(legend_kw or {}))
            return cast("BrokenAxes", self)

        gx, gy1 = extract_xy(data=data, x=x, y=raw_y1)
        if gx is None or gy1 is None:
            raise ValueError("fill_between() requires x and y1")
        gy2 = (
            extract_1d_values(data=data, key_or_values=y2)
            if (data is not None and isinstance(y2, str))
            else y2
        )
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y1_num, _, y_dt = to_numeric_or_categorical(gy1)
        if len(y1_num) == 1 and len(x_num) > 1:
            y1_num = np.full(len(x_num), float(y1_num[0]), dtype=np.float64)
        self._sync_axis_types(x_cats, None, x_dt, y_dt)

        x_f, y1_f = _to_float_array(x_num).ravel(), _to_float_array(y1_num).ravel()
        y2_f = (
            np.full(x_f.shape, float(np.asarray(gy2).item()), dtype=np.float64)
            if np.isscalar(gy2)
            else np.broadcast_to(
                _to_float_array(to_numeric_or_categorical(gy2)[0]).ravel(), x_f.shape
            ).copy()
        )
        single_lbl = str(eff_label) if eff_label is not None else None

        if negpos:
            pos_col, neg_col = poscolor or "#d62728", negcolor or "#1f77b4"
            base_valid = np.isfinite(x_f) & np.isfinite(y1_f) & np.isfinite(y2_f)
            if where is not None:
                base_valid &= np.broadcast_to(np.asarray(where, dtype=bool), x_f.shape)
            pos_lbl_used = False
            for s_i, e_i in finite_runs(base_valid):
                if e_i - s_i < 2:
                    continue
                pos_runs, neg_runs = split_negpos_runs(
                    x_f[s_i:e_i], y1_f[s_i:e_i], y2_f[s_i:e_i]
                )
                for px, py1, py2 in pos_runs:
                    _emit_band(
                        px,
                        py1,
                        py2,
                        band_color=pos_col,
                        band_label=single_lbl if not pos_lbl_used else None,
                    )
                    pos_lbl_used = True
                for nx, ny1, ny2 in neg_runs:
                    _emit_band(nx, ny1, ny2, band_color=neg_col, band_label=None)
        else:
            _emit_band(
                x_f,
                y1_f,
                y2_f,
                band_color=_pick_color(0),
                band_label=single_lbl,
                where_arr=where,
            )

        if legend:
            self.legend(**(legend_kw or {}))
        return cast("BrokenAxes", self)
