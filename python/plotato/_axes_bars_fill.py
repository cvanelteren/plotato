"""Filled region method (`fill_between`) for Plotato Axes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike, NumericScalar
from ._typing import (
    ColorLike,
    ColorSequence,
    CycleLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LabelLike,
)
import numpy as np
from ._axes_bars_grouped import _fill_between_fast_1d_numpy
from ._axes_helpers import (
    _ArtistHandle,
    _ArtistList,
    _coerce_single_color,
    _contiguous_true_runs,
)
from .colors import rgba_to_hex
from .data import (
    extract_1d_values,
    extract_xy,
    to_numeric_or_categorical,
)

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesBarsFillMixin(_MixinBase):
    """Filled region method (`fill_between`) for Plotato Axes."""

    def fill_between(
        self,
        x: DataKeyOrArray | None = None,
        y1: NumericScalar | ArrayLike | None = None,
        y2: NumericScalar | ArrayLike = 0.0,
        *,
        where: ArrayLike | None = None,
        interpolate: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        stack: bool = False,
        stacked: bool = False,
        data: DataContainer | None = None,
        hue: DataKeyOrArray | None = None,
        by: DataKeyOrArray | None = None,
        color: ColorLike | ColorSequence | None = None,
        colors: ColorLike | ColorSequence | None = None,
        facecolor: ColorLike | ColorSequence | None = None,
        fc: ColorLike | ColorSequence | None = None,
        alpha: float | None = 0.35,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        step: str | None = None,
        label: LabelLike | None = None,
        labels: Sequence[str] | None = None,
        cycle: CycleLike | None = None,
        cycle_kw: dict[str, object] | None = None,
        zorder: float | None = None,
        hatch: str | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
    ) -> Axes:
        r"""Fill the shaded vertical region between curves ``(x, y1)`` and ``(x, y2)``.

        Supports NaN-aware segmentation, boolean ``where`` masks with optional
        exact crossing ``interpolate``, two-color ``negpos`` sign splitting,
        stepped fills, and 2D/grouped stacked ribbons.

        Parameters
        ----------
        x : array-like, str, or None, optional
            Shared 1D x-coordinates (or column name when ``data`` is given;
            defaults to ``0, 1, ..., N - 1`` when only ``y1`` is passed).
        y1 : array-like, 2D array, str, or None, optional
            First boundary curve(s) along y (1D array, 2D array for multi-layer
            fills, or DataFrame column name).
        y2 : float or array-like, default 0.0
            Second boundary curve along y (scalar baseline or 1D array
            broadcastable to ``x``).
        where : array-like of bool or None, optional
            Boolean mask broadcastable to ``x`` selecting intervals to shade.
        interpolate : bool, default False
            If ``True``, linearly interpolate exact crossover points where
            ``y1 == y2`` when ``where`` changes between True and False.
        negpos : bool, default False
            If ``True``, fill ``y1 >= y2`` with ``poscolor`` and ``y1 < y2``
            with ``negcolor``.
        negcolor : str or None, optional
            Fill color where ``y1 < y2`` when ``negpos=True``.
        poscolor : str or None, optional
            Fill color where ``y1 >= y2`` when ``negpos=True``.
        stack : bool, default False
            If ``True``, stack multi-series 2D columns cumulatively.
        stacked : bool, default False
            Alias for ``stack`` enabling cumulative multi-series stacking.
        data : DataFrame or mapping of str to array-like, optional
            Optional tabular data source for column-name arguments.
        hue : str or array-like or None, optional
            Grouping variable splitting data into multiple color-coded bands.
        by : str or array-like or None, optional
            Alias for ``hue`` specifying the grouping variable.
        color : str, sequence of str, or Cycle, optional
            Fill color string or per-series color palette for shaded regions.
        colors : sequence of str or Cycle, optional
            Explicit per-series color palette overriding ``color``.
        facecolor : str, sequence of str, or None, optional
            Explicit polygon fill color(s) overriding ``color``.
        fc : str, sequence of str, or None, optional
            Short alias for ``facecolor`` specifying fill color(s).
        alpha : float or None, default 0.35
            Polygon fill opacity in ``[0, 1]``.
        edgecolor : str or None, optional
            Outline stroke color around the filled region(s).
        edgewidth : float or None, optional
            Outline stroke width in points.
        linewidth : float or None, optional
            Alias for ``edgewidth`` in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        step : {'pre', 'post', 'mid'} or None, optional
            Optional staircase step mode applied to the shaded boundaries.
        label : str or sequence of str or None, optional
            Legend label(s) for single or multi-series filled bands.
        labels : sequence of str or None, optional
            Explicit per-series legend labels overriding ``label``.
        cycle : str, sequence of str, or Cycle, optional
            Custom color cycle for multi-series fills.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building ``cycle``.
        zorder : int, float, or None, optional
            Drawing order relative to other artists.
        hatch : str or None, optional
            Hatching pattern string applied to the shaded polygon(s).
        colorbar : bool, str, or None, optional
            Optional colorbar directive forwarded to the guide helper.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.

        Returns
        -------
        Axes or _ArtistList
            The filled band handle (or ``_ArtistList`` for multi-series fills),
            retaining axes chaining semantics.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 120)
        >>> mean = np.sin(0.7 * x) * np.exp(-0.12 * x)
        >>> ci = 0.14 + 0.08 * np.exp(-0.15 * x)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.fill_between(x, mean - ci, mean + ci, color="#0f766e", alpha=0.28, label="95% CI")
        >>> ax.plot(x, mean, color="#0f766e", linewidth=1.8, label="Mean")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Amplitude ($y$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("fill_between_ci_band.svg")
        """
        # Support positional DataFrame/Dataset as first arg when hue/by or column names are used
        if zorder is not None and not isinstance(zorder, bool):
            zorder = round(float(zorder))

        if (
            type(x) is np.ndarray
            and type(y1) is np.ndarray
            and not (negpos or stack or stacked)
            and (where is step is data is hue is None)
            and (by is cycle is cycle_kw is colors is colorbar is legend is None)
        ):
            c_ = color if color is not None else facecolor
            c_ = c_ if c_ is not None else fc
            ew_ = edgewidth if edgewidth is not None else linewidth
            ew_ = ew_ if ew_ is not None else lw
            lb_ = labels if labels is not None else label
            res = _fill_between_fast_1d_numpy(
                self, x, y1, y2, c_, alpha, edgecolor, ew_, lb_, zorder, hatch
            )
            if res is not None:
                return res
        if (
            data is None
            and x is not None
            and (hue is not None or by is not None)
            and hasattr(x, "columns")
            and (hasattr(x, "iloc") or hasattr(x, "get_column"))
        ):
            data = cast("DataContainer", x)
            x = None

        if hue is not None or by is not None:
            hue_key = hue if hue is not None else by
            gx_all, gy1_all = extract_xy(data=data, x=x, y=y1)
            if isinstance(y2, str) and data is not None:
                _, gy2_all = extract_xy(data=data, x=x, y=y2)
            elif np.isscalar(y2):
                gy2_all = None
            else:
                gy2_all = np.asarray(y2, dtype=np.float64).ravel()
            hue_arr = extract_1d_values(data=data, key_or_values=hue_key)
            hue_list = hue_arr.tolist()
            levels_h = list(dict.fromkeys(hue_list))
            call_cols = self._resolve_call_cycle(cycle, cycle_kw)
            for idx, lvl in enumerate(levels_h):
                mask = np.array([v == lvl for v in hue_list], dtype=bool)
                sub_x = (
                    gx_all[mask]
                    if gx_all is not None
                    else np.arange(int(mask.sum()), dtype=np.float64)
                )
                sub_y1 = (
                    gy1_all[mask]
                    if gy1_all is not None
                    else np.zeros(int(mask.sum()), dtype=np.float64)
                )
                sub_y2: Any = gy2_all[mask] if gy2_all is not None else y2
                grp_col = (
                    color
                    if color is not None
                    else (call_cols[idx % len(call_cols)] if call_cols else None)
                )
                self.fill_between(
                    sub_x,
                    sub_y1,
                    sub_y2,
                    where=where,
                    interpolate=interpolate,
                    negpos=negpos,
                    negcolor=negcolor,
                    poscolor=poscolor,
                    color=grp_col,
                    facecolor=facecolor,
                    fc=fc,
                    alpha=alpha,
                    edgecolor=edgecolor,
                    edgewidth=edgewidth,
                    linewidth=linewidth,
                    label=str(lvl),
                    zorder=zorder,
                    hatch=hatch,
                )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return cast("Axes", self)
        if color is None:
            eff_fc = facecolor if facecolor is not None else fc
            if eff_fc is not None:
                if (
                    isinstance(eff_fc, (tuple, list))
                    and len(eff_fc) in (3, 4)
                    and all(isinstance(v, (int, float, np.number)) for v in eff_fc)
                ):
                    nums = [float(np.asarray(v, dtype=np.float64)) for v in eff_fc]
                    color = rgba_to_hex(
                        (nums[0], nums[1], nums[2]), include_alpha=False
                    )
                    if len(nums) == 4:
                        alpha = nums[3]
                else:
                    color = eff_fc
        else:
            color = _coerce_single_color(color)
        if alpha is None:
            alpha = 0.35
        raw_y1 = y1
        if y1 is None and data is None:
            raw_y1 = x
            y_probe = np.asarray(raw_y1)
            n_x = y_probe.shape[0] if y_probe.ndim >= 1 else 1
            x = np.arange(n_x, dtype=np.float64)

        ew = edgewidth if edgewidth is not None else linewidth
        is_stacked = bool(stack or stacked)
        eff_label = labels if labels is not None else label
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        if call_colors is None and colors is not None:
            if isinstance(colors, str):
                call_colors = [colors]
            elif isinstance(colors, Sequence):
                call_colors = [str(c) for c in colors]
        if call_colors is None and isinstance(color, (list, tuple)):
            call_colors = [str(c) for c in color]

        if data is None and raw_y1 is not None:
            y1_probe = np.asarray(raw_y1)
            if y1_probe.ndim == 2:
                y_2d = np.asarray(y1_probe, dtype=np.float64)
                x_num, x_cats, x_dt = to_numeric_or_categorical(x)
                self._apply_auto_axis_types(x_cats, None, x_dt, False)
                if x is not None:
                    self._apply_temporal_x_ticks(x, x_num, x_dt)
                mat = (
                    y_2d
                    if y_2d.shape[0] == x_num.size
                    else (y_2d.T if y_2d.shape[1] == x_num.size else y_2d)
                )
                n_cols = mat.shape[1]
                if isinstance(eff_label, (list, tuple)):
                    col_labels = [str(l) if l is not None else None for l in eff_label]
                elif hasattr(raw_y1, "columns") and eff_label is None:
                    col_labels = [str(c) for c in getattr(raw_y1, "columns")]
                else:
                    col_labels = [
                        str(eff_label) if (eff_label is not None and i == 0) else None
                        for i in range(n_cols)
                    ]

                if isinstance(y2, (int, float, np.floating, np.integer)):
                    base = np.full(x_num.size, float(y2), dtype=np.float64)
                else:
                    y2_num, _, _ = to_numeric_or_categorical(y2)
                    base = np.broadcast_to(
                        np.asarray(y2_num, dtype=np.float64), (x_num.size,)
                    ).copy()

                cum = base.copy()
                single_color = color if isinstance(color, str) else None
                fb_handles: list[_ArtistHandle] = []
                for col_idx in range(n_cols):
                    col_vals = mat[:, col_idx]
                    if is_stacked:
                        y_low = cum.copy()
                        cum = cum + col_vals
                        y_high = cum.copy()
                    else:
                        y_low = base
                        y_high = col_vals
                    col_color = (
                        single_color
                        if single_color is not None
                        else (
                            call_colors[col_idx % len(call_colors)]
                            if call_colors
                            else None
                        )
                    )
                    col_lbl = col_labels[col_idx] if col_idx < len(col_labels) else None
                    self._handle.add_fill_between(
                        self._id,
                        x_num,
                        y_high,
                        y2=y_low,
                        color=col_color,
                        alpha=float(alpha),
                        edgecolor=edgecolor,
                        edgewidth=ew,
                        label=col_lbl,
                        zorder=zorder,
                        hatch=hatch,
                    )
                    fb_handles.append(
                        _ArtistHandle(
                            self,
                            kind="patch",
                            label=col_lbl,
                            color=col_color,
                            alpha=float(alpha),
                        )
                    )
                self.collections.extend(fb_handles)
                self._maybe_add_guides(
                    None,
                    colorbar=colorbar,
                    colorbar_kw=colorbar_kw,
                    legend=legend,
                    legend_kw=legend_kw,
                )
                return cast("Axes", _ArtistList(self, fb_handles))

        gx, gy1 = extract_xy(data=data, x=x, y=raw_y1)
        if gx is None or gy1 is None:
            raise ValueError("fill_between() requires x and y1")
        if data is not None and isinstance(y2, str):
            gy2 = extract_1d_values(data=data, key_or_values=y2)
        else:
            gy2 = y2

        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y1_num, _, y_dt = to_numeric_or_categorical(gy1)
        if len(y1_num) == 1 and len(x_num) > 1:
            y1_num = np.full(len(x_num), float(y1_num[0]), dtype=np.float64)
        self._apply_auto_axis_types(x_cats, None, x_dt, y_dt)

        single_col = color if isinstance(color, str) or color is None else str(color)
        single_lbl = str(eff_label) if eff_label is not None else None
        if ew is None and lw is not None:
            ew = float(lw)

        def _apply_step_fill(
            xa: np.ndarray, y1a: np.ndarray, y2a: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if step is None or xa.size < 2:
                return xa, y1a, y2a
            mode = str(step).strip().lower()
            if mode in ("steps-pre", "pre"):
                mode = "pre"
            elif mode in ("steps-post", "post", "steps"):
                mode = "post"
            elif mode in ("steps-mid", "mid"):
                mode = "mid"
            elif mode in ("", "none", "default"):
                return xa, y1a, y2a
            else:
                raise ValueError(
                    f"step must be 'pre', 'post', 'mid', or None; got {step!r}"
                )
            n = xa.size
            if mode == "pre":
                xn = np.empty(2 * n - 1, dtype=np.float64)
                xn[0::2] = xa
                xn[1::2] = xa[:-1]
                y1n = np.empty(2 * n - 1, dtype=np.float64)
                y1n[0] = y1a[0]
                y1n[1::2] = y1a[1:]
                y1n[2::2] = y1a[1:]
                y2n = np.empty(2 * n - 1, dtype=np.float64)
                y2n[0] = y2a[0]
                y2n[1::2] = y2a[1:]
                y2n[2::2] = y2a[1:]
                return xn, y1n, y2n
            if mode == "post":
                xn = np.empty(2 * n - 1, dtype=np.float64)
                xn[0::2] = xa
                xn[1::2] = xa[1:]
                y1n = np.empty(2 * n - 1, dtype=np.float64)
                y1n[:-1:2] = y1a[:-1]
                y1n[1::2] = y1a[:-1]
                y1n[-1] = y1a[-1]
                y2n = np.empty(2 * n - 1, dtype=np.float64)
                y2n[:-1:2] = y2a[:-1]
                y2n[1::2] = y2a[:-1]
                y2n[-1] = y2a[-1]
                return xn, y1n, y2n
            xm = 0.5 * (xa[:-1] + xa[1:])
            xn = np.empty(2 * n, dtype=np.float64)
            xn[0] = xa[0]
            xn[1:-1:2] = xm
            xn[2:-1:2] = xm
            xn[-1] = xa[-1]
            return xn, np.repeat(y1a, 2), np.repeat(y2a, 2)

        if where is not None or negpos:
            x_arr = np.asarray(x_num, dtype=np.float64)
            y1_arr = np.asarray(y1_num, dtype=np.float64)
            if isinstance(gy2, (int, float, np.floating, np.integer)):
                y2_arr = np.full_like(y1_arr, float(gy2))
            else:
                y2_num, _, _ = to_numeric_or_categorical(gy2)
                y2_arr = np.broadcast_to(
                    np.asarray(y2_num, dtype=np.float64), y1_arr.shape
                ).copy()

            base_mask = (
                np.ones(x_arr.size, dtype=bool)
                if where is None
                else np.broadcast_to(np.asarray(where, dtype=bool), x_arr.shape)
            )

            def _emit_masked(
                mask: np.ndarray, seg_color: str | None, seg_label: str | None
            ) -> str | None:
                runs = _contiguous_true_runs(mask)
                emitted = False
                resolved_seg_col = seg_color
                n_pts = x_arr.size
                for s, e in runs:
                    xs_seg = x_arr[s:e]
                    y1s_seg = y1_arr[s:e]
                    y2s_seg = y2_arr[s:e]
                    if interpolate:
                        # False -> True boundary (s - 1, s)
                        if s > 0:
                            d0 = float(y1_arr[s - 1] - y2_arr[s - 1])
                            d1 = float(y1_arr[s] - y2_arr[s])
                            if (
                                math.isfinite(d0)
                                and math.isfinite(d1)
                                and (d0 * d1 < 0.0 or (d0 == 0.0 and d1 != 0.0))
                            ):
                                t = d0 / (d0 - d1)
                                xc = float(x_arr[s - 1]) + t * float(
                                    x_arr[s] - x_arr[s - 1]
                                )
                                yc = float(y1_arr[s - 1]) + t * float(
                                    y1_arr[s] - y1_arr[s - 1]
                                )
                                xs_seg = np.concatenate(([xc], xs_seg))
                                y1s_seg = np.concatenate(([yc], y1s_seg))
                                y2s_seg = np.concatenate(([yc], y2s_seg))
                        # True -> False boundary (e - 1, e)
                        if e < n_pts:
                            d0 = float(y1_arr[e - 1] - y2_arr[e - 1])
                            d1 = float(y1_arr[e] - y2_arr[e])
                            if (
                                math.isfinite(d0)
                                and math.isfinite(d1)
                                and (d0 * d1 < 0.0 or (d1 == 0.0 and d0 != 0.0))
                            ):
                                t = d0 / (d0 - d1)
                                xc = float(x_arr[e - 1]) + t * float(
                                    x_arr[e] - x_arr[e - 1]
                                )
                                yc = float(y1_arr[e - 1]) + t * float(
                                    y1_arr[e] - y1_arr[e - 1]
                                )
                                xs_seg = np.concatenate((xs_seg, [xc]))
                                y1s_seg = np.concatenate((y1s_seg, [yc]))
                                y2s_seg = np.concatenate((y2s_seg, [yc]))
                    if xs_seg.size < 2:
                        continue
                    if resolved_seg_col is None:
                        resolved_seg_col = self._handle.next_cycle_color(self._id)
                    xs, y1s, y2s = _apply_step_fill(xs_seg, y1s_seg, y2s_seg)
                    self._handle.add_fill_between(
                        self._id,
                        xs,
                        y1s,
                        y2=y2s,
                        color=resolved_seg_col,
                        alpha=float(alpha),
                        edgecolor=edgecolor,
                        edgewidth=ew,
                        label=seg_label if not emitted else None,
                        zorder=zorder,
                        hatch=hatch,
                    )
                    emitted = True
                return resolved_seg_col

            if negpos:
                pos_col = poscolor if poscolor is not None else "#d62728"
                neg_col = negcolor if negcolor is not None else "#1f77b4"
                _emit_masked(base_mask & (y1_arr >= y2_arr), pos_col, single_lbl)
                _emit_masked(base_mask & (y1_arr < y2_arr), neg_col, None)
            else:
                single_col = _emit_masked(base_mask, single_col, single_lbl)
        else:
            x_arr = np.asarray(x_num, dtype=np.float64)
            y1_arr = np.asarray(y1_num, dtype=np.float64)
            y1_fin = np.isfinite(y1_arr)
            y2_fin = (
                np.isfinite(np.asarray(gy2, dtype=np.float64))
                if gy2 is not None
                else np.ones_like(y1_fin, dtype=bool)
            )
            x_fin = np.isfinite(x_arr)
            finite_mask = x_fin & y1_fin & y2_fin
            if np.any(finite_mask):
                if not np.all(finite_mask):
                    if isinstance(gy2, (int, float, np.floating, np.integer)):
                        y2_arr = np.full_like(y1_arr, float(gy2))
                    else:
                        y2_num, _, _ = to_numeric_or_categorical(gy2)
                        y2_arr = np.broadcast_to(
                            np.asarray(y2_num, dtype=np.float64), y1_arr.shape
                        ).copy()
                    seg_col = (
                        single_col
                        if single_col is not None
                        else self._handle.next_cycle_color(self._id)
                    )
                    emitted = False
                    i = 0
                    n_pts = finite_mask.size
                    while i < n_pts:
                        if not finite_mask[i]:
                            i += 1
                            continue
                        j = i + 1
                        while j < n_pts and finite_mask[j]:
                            j += 1
                        sx = x_arr[i:j]
                        sy1 = y1_arr[i:j]
                        sy2 = y2_arr[i:j]
                        if step is not None:
                            sx, sy1, sy2 = _apply_step_fill(sx, sy1, sy2)
                        self._handle.add_fill_between(
                            self._id,
                            sx,
                            sy1,
                            y2=sy2,
                            color=seg_col,
                            alpha=float(alpha),
                            edgecolor=edgecolor,
                            edgewidth=ew,
                            label=single_lbl if not emitted else None,
                            zorder=zorder,
                            hatch=hatch,
                        )
                        emitted = True
                        i = j
                else:
                    if step is not None:
                        if isinstance(gy2, (int, float, np.floating, np.integer)):
                            y2_arr = np.full_like(y1_arr, float(gy2))
                        else:
                            y2_num, _, _ = to_numeric_or_categorical(gy2)
                            y2_arr = np.broadcast_to(
                                np.asarray(y2_num, dtype=np.float64), y1_arr.shape
                            ).copy()
                        x_out, y1_out, y2_out = _apply_step_fill(x_arr, y1_arr, y2_arr)
                    else:
                        x_out, y1_out, y2_out = x_num, y1_num, gy2
                    self._handle.add_fill_between(
                        self._id,
                        x_out,
                        y1_out,
                        y2=y2_out,
                        color=single_col,
                        alpha=float(alpha),
                        edgecolor=edgecolor,
                        edgewidth=ew,
                        label=single_lbl,
                        zorder=zorder,
                        hatch=hatch,
                    )

        fb_handle = _ArtistHandle(
            self,
            kind="patch",
            label=single_lbl,
            color=single_col,
            edgecolor=edgecolor,
            linewidth=ew,
            alpha=float(alpha),
            hatch=hatch,
        )
        self.collections.append(fb_handle)
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return cast("Axes", fb_handle)
