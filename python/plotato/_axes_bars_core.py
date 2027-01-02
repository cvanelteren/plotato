"""Core bar implementation, vector-property bars, and bar errorbar helpers for Plotato Axes."""

from __future__ import annotations

import logging

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
import numpy as np
from ._axes_helpers import (
    _ArtistHandle,
    _ArtistList,
    _normalize_hatch,
)
from .colors import rgba_to_hex
from .data import (
    extract_grouped_hue,
    extract_xy,
    to_numeric_or_categorical,
)

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _AxesBarsCoreMixin(_MixinBase):
    """Core bar implementation, vector-property bars, and bar errorbar helpers for Plotato Axes."""

    def _bar_impl_vector_props(
        self,
        *,
        pos_arr: np.ndarray,
        val_arr: np.ndarray,
        width: object,
        color: object,
        edgecolor: object,
        alpha: object,
        hatch: object,
        bottom: object,
        eff_w: float,
        scalar_alpha: float,
        scalar_color: str | None,
        scalar_ec: str | None,
        scalar_hatch: str | None,
        edgewidth: float | None,
        horizontal: bool,
        label: object,
        final_cats: list[str] | None,
        zorder: int | None,
        call_colors: list[str] | None,
        bar_labels: object,
        bar_labels_kw: Mapping[str, object] | None,
    ) -> _ArtistList:
        bar_handles: list[_ArtistHandle] = []
        n_bars = pos_arr.size
        w_seq = (
            np.broadcast_to(np.asarray(width, dtype=np.float64), (n_bars,))
            if isinstance(width, (list, tuple, np.ndarray))
            else np.full(n_bars, eff_w, dtype=np.float64)
        )
        a_seq = (
            np.broadcast_to(np.asarray(alpha, dtype=np.float64), (n_bars,))
            if isinstance(alpha, (list, tuple, np.ndarray))
            else np.full(n_bars, scalar_alpha, dtype=np.float64)
        )
        c_seq = (
            list(color)
            if isinstance(color, (list, tuple, np.ndarray))
            else [scalar_color] * n_bars
        )
        ec_seq = (
            list(edgecolor)
            if isinstance(edgecolor, (list, tuple, np.ndarray))
            else [scalar_ec] * n_bars
        )
        h_seq = (
            list(hatch)
            if isinstance(hatch, (list, tuple, np.ndarray))
            else [scalar_hatch] * n_bars
        )
        h_seq_norm = [_normalize_hatch(hi, strict=True) for hi in h_seq]
        bot_arr = (
            None
            if bottom is None
            else np.broadcast_to(np.asarray(bottom, dtype=np.float64), (n_bars,))
        )
        default_col = (
            call_colors[0] if call_colors else self._handle.next_cycle_color(self._id)
        )
        emitted_any = False
        for i in range(n_bars):
            if not (
                np.isfinite(pos_arr[i])
                and np.isfinite(val_arr[i])
                and np.isfinite(w_seq[i])
            ):
                continue
            if bot_arr is not None and not np.isfinite(bot_arr[i]):
                continue
            ci = c_seq[i % len(c_seq)]
            if isinstance(ci, (list, tuple, np.ndarray)) and len(ci) in (3, 4):
                ci = rgba_to_hex(
                    tuple(float(v) for v in ci), include_alpha=(len(ci) == 4)
                )
            elif ci is None:
                ci = default_col
            else:
                ci = str(ci)
            eci = ec_seq[i % len(ec_seq)]
            eci_str = None if eci is None else str(eci)
            hi_str = h_seq_norm[i % len(h_seq_norm)]
            self._handle.add_bar(
                self._id,
                pos_arr[i : i + 1],
                val_arr[i : i + 1],
                width=float(w_seq[i]),
                bottoms=bot_arr[i : i + 1] if bot_arr is not None else None,
                horizontal=horizontal,
                color=ci,
                edgecolor=eci_str,
                edgewidth=edgewidth,
                alpha=float(a_seq[i]),
                label=(label if isinstance(label, str) or label is None else str(label))
                if not emitted_any
                else None,
                category_labels=final_cats if not emitted_any else None,
                zorder=zorder,
                hatch=hi_str,
            )
            emitted_any = True
        if bar_labels:
            bl_kw = dict(bar_labels_kw) if bar_labels_kw is not None else {}
            if isinstance(bar_labels, str):
                bl_kw.setdefault("fmt", bar_labels)
            self.bar_label(pos_arr, val_arr, horizontal=horizontal, **bl_kw)
        bar_handles.append(
            _ArtistHandle(
                self,
                kind="patch",
                label=label if isinstance(label, str) or label is None else str(label),
                color=default_col,
                alpha=scalar_alpha,
            )
        )
        return _ArtistList(self, bar_handles)

    def _bar_impl(
        self,
        pos_arg: Any,
        val_arg: Any,
        width: Any,
        bottom: object,
        horizontal: bool,
        data: Any,
        hue: object,
        by: object,
        color: Any,
        edgecolor: object,
        edgewidth: float | None,
        alpha: Any,
        label: object,
        tick_label: list[str] | None,
        zorder: int | None,
        hatch: object = None,
        stacked: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        call_colors: list[str] | None = None,
        absolute_width: bool | None = None,
        bar_labels: object = None,
        bar_labels_kw: Mapping[str, object] | None = None,
        align: str = "center",
        autoformat: bool = True,
    ) -> _ArtistList:
        # Support 1-arg bar(values) when height/width omitted
        auto_val_label: str | None = None
        if val_arg is None and pos_arg is not None:
            if data is None:
                val_arg = pos_arg
                pos_arg = None
            elif isinstance(pos_arg, str) and hasattr(data, "__getitem__"):
                try:
                    auto_val_label = str(pos_arg)
                    col_series = data[pos_arg]
                    val_arg = np.asarray(col_series, dtype=np.float64)
                    if hasattr(data, "index"):
                        pos_arg = list(data.index)
                    else:
                        pos_arg = None
                    data = None
                except (AttributeError, KeyError, TypeError, ValueError) as _exc:
                    _LOGGER.debug(
                        "_axes_bars_core._bar_impl: suppressed %s: %s",
                        type(_exc).__name__,
                        _exc,
                    )
        if autoformat and auto_val_label:
            if horizontal:
                self._apply_autoformat_labels(auto_val_label, None)
            else:
                self._apply_autoformat_labels(None, auto_val_label)

        # Extract DataFrame index as category labels when passing a DataFrame directly
        df_index_cats: list[str] | None = None
        if (
            data is None
            and pos_arg is None
            and val_arg is not None
            and hasattr(val_arg, "index")
        ):
            try:
                idx_vals = list(val_arg.index)
                if idx_vals and any(isinstance(v, str) for v in idx_vals):
                    df_index_cats = [str(v) for v in idx_vals]
            except (AttributeError, TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "_axes_bars_core._bar_impl: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )

        # Coerce 3/4-tuple RGBA single color cleanly (e.g. from Seaborn histplot)
        if (
            isinstance(color, (tuple, list, np.ndarray))
            and not isinstance(color, str)
            and len(color) in (3, 4)
            and all(isinstance(v, (int, float, np.number)) for v in color)
        ):
            if len(color) == 4 and isinstance(
                alpha, (int, float, np.floating, np.integer)
            ):
                alpha = float(color[3]) * float(alpha)
            color = rgba_to_hex(tuple(float(v) for v in color[:3]), include_alpha=False)
        if (
            isinstance(edgecolor, (tuple, list, np.ndarray))
            and not isinstance(edgecolor, str)
            and len(edgecolor) in (3, 4)
            and all(isinstance(v, (int, float, np.number)) for v in edgecolor)
        ):
            edgecolor = rgba_to_hex(
                tuple(float(v) for v in edgecolor[:3]), include_alpha=False
            )

        eff_abs_width = absolute_width
        if eff_abs_width is None and (
            str(align).strip().lower() == "edge" or not np.isscalar(width)
        ):
            eff_abs_width = True

        def _eff_bar_width(base_w: float, pos_arr: np.ndarray) -> float:
            if eff_abs_width is not True and pos_arr.size >= 2:
                diffs = np.abs(np.diff(np.sort(pos_arr)))
                pos_diffs = diffs[diffs > 1e-12]
                if pos_diffs.size > 0:
                    return float(base_w) * float(np.median(pos_diffs))
            return float(base_w)

        scalar_width = (
            float(width)
            if isinstance(width, (int, float, np.floating, np.integer))
            else float(np.nanmean(np.asarray(width, dtype=np.float64)))
        )
        scalar_alpha = (
            float(alpha)
            if isinstance(alpha, (int, float, np.floating, np.integer))
            else float(np.nanmean(np.asarray(alpha, dtype=np.float64)))
        )
        scalar_color = color if (color is None or isinstance(color, str)) else None
        scalar_ec = (
            edgecolor if (edgecolor is None or isinstance(edgecolor, str)) else None
        )
        scalar_hatch = (
            _normalize_hatch(hatch, strict=True)
            if (hatch is None or isinstance(hatch, str))
            else None
        )

        groups = extract_grouped_hue(data=data, x=pos_arg, y=val_arg, hue=hue, by=by)
        has_hue = (hue is not None) or (by is not None)
        bar_handles: list[_ArtistHandle] = []

        if has_hue and len(groups) > 0:
            return self._bar_impl_grouped_hue(
                groups=groups,
                data=data,
                pos_arg=pos_arg,
                val_arg=val_arg,
                bottom=bottom,
                horizontal=horizontal,
                stacked=stacked,
                scalar_width=scalar_width,
                scalar_alpha=scalar_alpha,
                scalar_color=scalar_color,
                scalar_ec=scalar_ec,
                scalar_hatch=scalar_hatch,
                edgewidth=edgewidth,
                label=label,
                zorder=zorder,
                call_colors=call_colors,
                eff_bar_width=_eff_bar_width,
            )

        # Handle 2D val_arg directly (no data/hue)
        if data is None and val_arg is not None:
            val_raw = np.asarray(val_arg)
            if val_raw.ndim == 2:
                return self._bar_impl_2d_matrix(
                    val_raw=val_raw,
                    pos_arg=pos_arg,
                    df_index_cats=df_index_cats,
                    tick_label=tick_label,
                    bottom=bottom,
                    horizontal=horizontal,
                    stacked=stacked,
                    scalar_width=scalar_width,
                    scalar_alpha=scalar_alpha,
                    scalar_color=scalar_color,
                    scalar_ec=scalar_ec,
                    scalar_hatch=scalar_hatch,
                    edgewidth=edgewidth,
                    label=label,
                    zorder=zorder,
                    call_colors=call_colors,
                    eff_bar_width=_eff_bar_width,
                )

        gx, gy = extract_xy(data=data, x=pos_arg, y=val_arg)
        if gy is None:
            raise ValueError("bar() requires bar values")
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        pos_num, cats, pos_dt = to_numeric_or_categorical(gx)
        val_num, _, val_dt = to_numeric_or_categorical(gy)
        final_cats = (
            tick_label
            if tick_label is not None
            else (cats if cats is not None else df_index_cats)
        )
        if horizontal:
            self._apply_auto_axis_types(None, final_cats, val_dt, pos_dt)
        else:
            self._apply_auto_axis_types(final_cats, None, pos_dt, val_dt)

        pos_arr = np.asarray(pos_num, dtype=np.float64)
        val_arr = np.asarray(val_num, dtype=np.float64)
        eff_w = _eff_bar_width(scalar_width, pos_arr)
        is_edge_align = str(align).strip().lower() == "edge"
        if is_edge_align and pos_arr.size > 0:
            if not np.isscalar(width):
                w_shift = np.broadcast_to(
                    np.asarray(width, dtype=np.float64).ravel(), (pos_arr.size,)
                )
                pos_arr = pos_arr + 0.5 * w_shift
            else:
                pos_arr = pos_arr + 0.5 * eff_w

        # Support vector per-bar properties (width, color, edgecolor, alpha, hatch)
        has_vec_prop = any(
            isinstance(v, (list, tuple, np.ndarray))
            for v in (width, color, edgecolor, alpha, hatch)
        )
        if has_vec_prop and not negpos and pos_arr.size > 0:
            return self._bar_impl_vector_props(
                pos_arr=pos_arr,
                val_arr=val_arr,
                width=width,
                color=color,
                edgecolor=edgecolor,
                alpha=alpha,
                hatch=hatch,
                bottom=bottom,
                eff_w=eff_w,
                scalar_alpha=scalar_alpha,
                scalar_color=scalar_color,
                scalar_ec=scalar_ec,
                scalar_hatch=scalar_hatch,
                edgewidth=edgewidth,
                horizontal=horizontal,
                label=label,
                final_cats=final_cats,
                zorder=zorder,
                call_colors=call_colors,
                bar_labels=bar_labels,
                bar_labels_kw=bar_labels_kw,
            )

        if negpos:
            pos_col = poscolor if poscolor is not None else "#d62728"
            neg_col = negcolor if negcolor is not None else "#1f77b4"
            bot_arr = (
                None
                if bottom is None
                else np.broadcast_to(
                    np.asarray(bottom, dtype=np.float64), val_arr.shape
                )
            )
            pos_mask = val_arr >= 0.0
            neg_mask = val_arr < 0.0
            if np.any(pos_mask):
                self._handle.add_bar(
                    self._id,
                    pos_arr[pos_mask],
                    val_arr[pos_mask],
                    width=eff_w,
                    bottoms=bot_arr[pos_mask] if bot_arr is not None else None,
                    horizontal=horizontal,
                    color=pos_col,
                    edgecolor=scalar_ec,
                    edgewidth=edgewidth,
                    alpha=scalar_alpha,
                    label=label
                    if isinstance(label, str) or label is None
                    else str(label),
                    category_labels=None,
                    zorder=zorder,
                    hatch=scalar_hatch,
                )
            if np.any(neg_mask):
                self._handle.add_bar(
                    self._id,
                    pos_arr[neg_mask],
                    val_arr[neg_mask],
                    width=eff_w,
                    bottoms=bot_arr[neg_mask] if bot_arr is not None else None,
                    horizontal=horizontal,
                    color=neg_col,
                    edgecolor=scalar_ec,
                    edgewidth=edgewidth,
                    alpha=scalar_alpha,
                    label=None
                    if np.any(pos_mask)
                    else (
                        label if isinstance(label, str) or label is None else str(label)
                    ),
                    category_labels=None,
                    zorder=zorder,
                    hatch=scalar_hatch,
                )
            if bar_labels:
                bl_kw = dict(bar_labels_kw) if bar_labels_kw is not None else {}
                if isinstance(bar_labels, str):
                    bl_kw.setdefault("fmt", bar_labels)
                self.bar_label(pos_arr, val_arr, horizontal=horizontal, **bl_kw)
            bar_handles.append(
                _ArtistHandle(
                    self,
                    kind="patch",
                    label=label
                    if isinstance(label, str) or label is None
                    else str(label),
                    color=pos_col,
                    alpha=scalar_alpha,
                )
            )
            return _ArtistList(self, bar_handles)

        use_col = (
            scalar_color
            if scalar_color is not None
            else (call_colors[0] if call_colors else None)
        )
        bot_arr_scalar = (
            None
            if bottom is None
            else np.broadcast_to(np.asarray(bottom, dtype=np.float64), val_arr.shape)
        )
        finite_bar_mask = np.isfinite(pos_arr) & np.isfinite(val_arr)
        if bot_arr_scalar is not None:
            finite_bar_mask = finite_bar_mask & np.isfinite(bot_arr_scalar)
        if not np.all(finite_bar_mask):
            emit_pos = pos_arr[finite_bar_mask]
            emit_val = val_arr[finite_bar_mask]
            emit_bot = (
                bot_arr_scalar[finite_bar_mask] if bot_arr_scalar is not None else None
            )
            emit_cats = (
                [c for c, keep in zip(final_cats, finite_bar_mask) if keep]
                if final_cats is not None and len(final_cats) == len(finite_bar_mask)
                else final_cats
            )
        else:
            emit_pos = pos_arr
            emit_val = val_arr
            emit_bot = bottom
            emit_cats = final_cats
        if emit_pos.size > 0:
            self._handle.add_bar(
                self._id,
                emit_pos,
                emit_val,
                width=eff_w,
                bottoms=emit_bot,
                horizontal=horizontal,
                color=use_col,
                edgecolor=scalar_ec,
                edgewidth=edgewidth,
                alpha=scalar_alpha,
                label=label if isinstance(label, str) or label is None else str(label),
                category_labels=emit_cats,
                zorder=zorder,
                hatch=scalar_hatch,
            )
        if bar_labels:
            bl_kw = dict(bar_labels_kw) if bar_labels_kw is not None else {}
            if isinstance(bar_labels, str):
                bl_kw.setdefault("fmt", bar_labels)
            self.bar_label(pos_arr, val_arr, horizontal=horizontal, **bl_kw)
        bar_handles.append(
            _ArtistHandle(
                self,
                kind="patch",
                label=label if isinstance(label, str) or label is None else str(label),
                color=use_col,
                alpha=scalar_alpha,
            )
        )
        return _ArtistList(self, bar_handles)

    def _draw_bar_errorbars(
        self,
        pos_arg: object,
        val_arg: object,
        bottom: object,
        err: object,
        horizontal: bool,
        ecolor: str = "#22252A",
        elinewidth: float = 1.25,
    ) -> None:
        if err is None:
            return
        gx, gy = extract_xy(data=None, x=pos_arg, y=val_arg)
        if gy is None:
            return
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        pos_num, _, _ = to_numeric_or_categorical(gx)
        val_num, _, _ = to_numeric_or_categorical(gy)
        base = (
            np.zeros_like(val_num, dtype=np.float64)
            if bottom is None
            else np.broadcast_to(np.asarray(bottom, dtype=np.float64), val_num.shape)
        )
        tops = base + val_num
        err_arr = np.asarray(err, dtype=np.float64)
        if err_arr.ndim == 2 and err_arr.shape[0] == 2:
            lo = tops - err_arr[0]
            hi = tops + err_arr[1]
        else:
            eb = np.broadcast_to(err_arr.ravel(), val_num.shape)
            lo = tops - eb
            hi = tops + eb
        if horizontal:
            stem_t = 0.015
            for p_i, lo_i, hi_i in zip(pos_num, lo, hi):
                if np.isfinite(p_i) and np.isfinite(lo_i) and np.isfinite(hi_i):
                    self.add_rect(
                        float(lo_i),
                        float(p_i) - 0.5 * stem_t,
                        max(1e-9, float(hi_i - lo_i)),
                        stem_t,
                        facecolor=ecolor,
                        edgecolor=ecolor,
                        edgewidth=0.0,
                        alpha=1.0,
                    )
        else:
            stem_w = max(1e-4, 0.028)
            for p_i, lo_i, hi_i in zip(pos_num, lo, hi):
                if np.isfinite(p_i) and np.isfinite(lo_i) and np.isfinite(hi_i):
                    self.add_rect(
                        float(p_i) - 0.5 * stem_w,
                        float(lo_i),
                        stem_w,
                        max(1e-9, float(hi_i - lo_i)),
                        facecolor=ecolor,
                        edgecolor=ecolor,
                        edgewidth=0.0,
                        alpha=1.0,
                    )
