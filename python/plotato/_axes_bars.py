"""Bar, area, fill_between, stackplot, span, and pie methods for Plotato Axes."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from . import data as _mp_data
from . import plot_types as _plot_types
from ._axes_helpers import (
    Mappable,
    _ArtistHandle,
    _ArtistList,
    _coerce_single_color,
    _contiguous_true_runs,
    _normalize_hatch,
    _to_float_array,
)
from .colors import Cycle, rgba_to_hex
from .data import (
    compute_dodged_offsets,
    encode_categories_with_order,
    extract_1d_values,
    extract_grouped_hue,
    extract_xy,
    is_categorical_array,
    to_numeric_or_categorical,
)
from .rc import rc

if TYPE_CHECKING:
    from .axes import Axes


class _AxesBarsMixin:
    """Bar, area, fill_between, stackplot, span, and pie methods for Plotato Axes."""

    def _bar_impl(
        self,
        pos_arg: Any,
        val_arg: Any,
        width: Any,
        bottom: Any,
        horizontal: bool,
        data: Any,
        hue: Any,
        by: Any,
        color: Any,
        edgecolor: Any,
        edgewidth: float | None,
        alpha: Any,
        label: Any,
        tick_label: list[str] | None,
        zorder: int | None,
        hatch: Any = None,
        stacked: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        call_colors: list[str] | None = None,
        absolute_width: bool | None = None,
        bar_labels: Any = None,
        bar_labels_kw: Mapping[str, Any] | None = None,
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
                except Exception:
                    pass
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
            except Exception:
                pass

        # Coerce 3/4-tuple RGBA single color cleanly (e.g. from Seaborn histplot)
        if (
            isinstance(color, (tuple, list, np.ndarray))
            and not isinstance(color, str)
            and len(color) in (3, 4)
            and all(isinstance(v, (int, float, np.number)) for v in color)
        ):
            if len(color) == 4 and np.isscalar(alpha):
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
            if np.isscalar(width)
            else float(np.nanmean(np.asarray(width, dtype=np.float64)))
        )
        scalar_alpha = (
            float(alpha)
            if np.isscalar(alpha)
            else float(np.nanmean(np.asarray(alpha, dtype=np.float64)))
        )
        scalar_color = color if (color is None or isinstance(color, str)) else None
        scalar_ec = (
            edgecolor if (edgecolor is None or isinstance(edgecolor, str)) else None
        )
        scalar_hatch = (
            _normalize_hatch(hatch)
            if (hatch is None or isinstance(hatch, str))
            else None
        )

        groups = extract_grouped_hue(data=data, x=pos_arg, y=val_arg, hue=hue, by=by)
        has_hue = (hue is not None) or (by is not None)
        bar_handles: list[_ArtistHandle] = []

        if has_hue and len(groups) > 0:
            raw_pos, _ = extract_xy(data=data, x=pos_arg, y=val_arg)
            if raw_pos is None:
                raise ValueError(
                    "bar() requires position coordinates when using hue/by"
                )
            is_cat = is_categorical_array(raw_pos)
            ordered_cats: list[str] | None = None
            if is_cat:
                _, ordered_cats = encode_categories_with_order(raw_pos)
                base_positions = list(range(len(ordered_cats)))
                if horizontal:
                    self._handle.format_axes(
                        self._id,
                        yticks=base_positions,
                        yticklabels=ordered_cats,
                    )
                else:
                    self._handle.format_axes(
                        self._id,
                        xticks=base_positions,
                        xticklabels=ordered_cats,
                    )

            if stacked:
                pos_accum: dict[float, float] = {}
                neg_accum: dict[float, float] = {}
                for idx, (hue_label, grp) in enumerate(groups):
                    gx = grp["x"]
                    gy = grp["y"]
                    if gx is None or gy is None:
                        raise ValueError(
                            "bar() requires both category/position and height/width data"
                        )
                    if is_cat:
                        pos_num, _ = encode_categories_with_order(gx, ordered_cats)
                    else:
                        pos_num, _, _ = to_numeric_or_categorical(gx)
                    pos_arr = np.asarray(pos_num, dtype=np.float64)
                    val_num, _, _ = to_numeric_or_categorical(gy)
                    base_arr = (
                        np.zeros(val_num.size, dtype=np.float64)
                        if bottom is None
                        else np.broadcast_to(
                            np.asarray(bottom, dtype=np.float64), val_num.shape
                        ).copy()
                    )
                    grp_bottoms = np.empty(val_num.size, dtype=np.float64)
                    for i in range(val_num.size):
                        pk = float(pos_arr[i])
                        vi = float(val_num[i])
                        if vi >= 0.0:
                            cur = pos_accum.get(pk, float(base_arr[i]))
                            grp_bottoms[i] = cur
                            pos_accum[pk] = cur + vi
                        else:
                            cur = neg_accum.get(pk, float(base_arr[i]))
                            grp_bottoms[i] = cur
                            neg_accum[pk] = cur + vi
                    grp_col = (
                        scalar_color
                        if scalar_color is not None
                        else (
                            call_colors[idx % len(call_colors)] if call_colors else None
                        )
                    )
                    grp_lbl = (
                        str(hue_label)
                        if hue_label is not None
                        else (
                            label
                            if isinstance(label, str) or label is None
                            else str(label)
                        )
                    )
                    self._handle.add_bar(
                        self._id,
                        pos_arr,
                        val_num,
                        width=_eff_bar_width(scalar_width, pos_arr),
                        bottoms=grp_bottoms,
                        horizontal=horizontal,
                        color=grp_col,
                        edgecolor=scalar_ec,
                        edgewidth=edgewidth,
                        alpha=scalar_alpha,
                        label=grp_lbl,
                        category_labels=None,
                        zorder=zorder,
                        hatch=scalar_hatch,
                    )
                    bar_handles.append(
                        _ArtistHandle(
                            self,
                            kind="patch",
                            label=grp_lbl,
                            color=grp_col,
                            alpha=scalar_alpha,
                        )
                    )
                return _ArtistList(self, bar_handles)

            offsets, dodged_w = compute_dodged_offsets(len(groups), scalar_width)
            for idx, (hue_label, grp) in enumerate(groups):
                gx = grp["x"]
                gy = grp["y"]
                if gx is None or gy is None:
                    raise ValueError(
                        "bar() requires both category/position and height/width data"
                    )
                if is_cat:
                    pos_num, _ = encode_categories_with_order(gx, ordered_cats)
                else:
                    pos_num, _, _ = to_numeric_or_categorical(gx)
                pos_dodged = np.asarray(pos_num, dtype=np.float64) + offsets[idx]
                val_num, _, _ = to_numeric_or_categorical(gy)
                grp_col = (
                    scalar_color
                    if scalar_color is not None
                    else (call_colors[idx % len(call_colors)] if call_colors else None)
                )
                grp_lbl = (
                    str(hue_label)
                    if hue_label is not None
                    else (
                        label if isinstance(label, str) or label is None else str(label)
                    )
                )
                self._handle.add_bar(
                    self._id,
                    pos_dodged,
                    val_num,
                    width=dodged_w,
                    bottoms=bottom,
                    horizontal=horizontal,
                    color=grp_col,
                    edgecolor=scalar_ec,
                    edgewidth=edgewidth,
                    alpha=scalar_alpha,
                    label=grp_lbl,
                    category_labels=None,
                    zorder=zorder,
                    hatch=scalar_hatch,
                )
                bar_handles.append(
                    _ArtistHandle(
                        self,
                        kind="patch",
                        label=grp_lbl,
                        color=grp_col,
                        alpha=scalar_alpha,
                    )
                )
            return _ArtistList(self, bar_handles)

        # Handle 2D val_arg directly (no data/hue)
        if data is None and val_arg is not None:
            val_raw = np.asarray(val_arg)
            if val_raw.ndim == 2:
                mat = np.asarray(val_raw, dtype=np.float64)
                nrows, ncols = mat.shape
                if pos_arg is None:
                    pos_num = np.arange(nrows, dtype=np.float64)
                    cats, pos_dt = df_index_cats, False
                else:
                    pos_num, cats, pos_dt = to_numeric_or_categorical(pos_arg)
                final_cats = tick_label if tick_label is not None else cats
                if horizontal:
                    self._apply_auto_axis_types(None, final_cats, False, pos_dt)
                else:
                    self._apply_auto_axis_types(final_cats, None, pos_dt, False)
                lbls = (
                    list(label)
                    if isinstance(label, (list, tuple))
                    else [label if i == 0 else None for i in range(ncols)]
                )
                eff_w_2d = _eff_bar_width(
                    scalar_width, np.asarray(pos_num, dtype=np.float64)
                )
                if stacked:
                    base_init = (
                        np.zeros(nrows, dtype=np.float64)
                        if bottom is None
                        else np.broadcast_to(
                            np.asarray(bottom, dtype=np.float64), (nrows,)
                        ).copy()
                    )
                    pos_cum = base_init.copy()
                    neg_cum = base_init.copy()
                    for j in range(ncols):
                        col_vals = mat[:, j]
                        col_bottoms = np.where(col_vals >= 0.0, pos_cum, neg_cum)
                        pos_cum = np.where(col_vals >= 0.0, pos_cum + col_vals, pos_cum)
                        neg_cum = np.where(col_vals < 0.0, neg_cum + col_vals, neg_cum)
                        col_col = (
                            scalar_color
                            if scalar_color is not None
                            else (
                                call_colors[j % len(call_colors)]
                                if call_colors
                                else None
                            )
                        )
                        col_lbl = lbls[j] if j < len(lbls) else None
                        self._handle.add_bar(
                            self._id,
                            pos_num,
                            col_vals,
                            width=eff_w_2d,
                            bottoms=col_bottoms,
                            horizontal=horizontal,
                            color=col_col,
                            edgecolor=scalar_ec,
                            edgewidth=edgewidth,
                            alpha=scalar_alpha,
                            label=str(col_lbl) if col_lbl is not None else None,
                            category_labels=final_cats if j == 0 else None,
                            zorder=zorder,
                            hatch=scalar_hatch,
                        )
                        bar_handles.append(
                            _ArtistHandle(
                                self,
                                kind="patch",
                                label=str(col_lbl) if col_lbl is not None else None,
                                color=col_col,
                                alpha=scalar_alpha,
                            )
                        )
                else:
                    offsets, dodged_w = compute_dodged_offsets(ncols, eff_w_2d)
                    for j in range(ncols):
                        col_col = (
                            scalar_color
                            if scalar_color is not None
                            else (
                                call_colors[j % len(call_colors)]
                                if call_colors
                                else None
                            )
                        )
                        col_lbl = lbls[j] if j < len(lbls) else None
                        self._handle.add_bar(
                            self._id,
                            np.asarray(pos_num, dtype=np.float64) + offsets[j],
                            mat[:, j],
                            width=dodged_w,
                            bottoms=bottom,
                            horizontal=horizontal,
                            color=col_col,
                            edgecolor=scalar_ec,
                            edgewidth=edgewidth,
                            alpha=scalar_alpha,
                            label=str(col_lbl) if col_lbl is not None else None,
                            category_labels=final_cats if j == 0 else None,
                            zorder=zorder,
                            hatch=scalar_hatch,
                        )
                        bar_handles.append(
                            _ArtistHandle(
                                self,
                                kind="patch",
                                label=str(col_lbl) if col_lbl is not None else None,
                                color=col_col,
                                alpha=scalar_alpha,
                            )
                        )
                return _ArtistList(self, bar_handles)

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
            bot_arr = (
                None
                if bottom is None
                else np.broadcast_to(np.asarray(bottom, dtype=np.float64), (n_bars,))
            )
            default_col = (
                call_colors[0]
                if call_colors
                else self._handle.next_cycle_color(self._id)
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
                hi = h_seq[i % len(h_seq)]
                hi_str = _normalize_hatch(hi)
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
                    label=(
                        label if isinstance(label, str) or label is None else str(label)
                    )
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
                    label=label
                    if isinstance(label, str) or label is None
                    else str(label),
                    color=default_col,
                    alpha=scalar_alpha,
                )
            )
            return _ArtistList(self, bar_handles)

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
        pos_arg: Any,
        val_arg: Any,
        bottom: Any,
        err: Any,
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

    def bar(
        self,
        x: Any = None,
        height: Any = None,
        width: Any = 0.8,
        bottom: Any = None,
        *,
        y: Any = None,
        yerr: Any = None,
        ecolor: str = "#22252A",
        elinewidth: float = 1.25,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fc: Any = None,
        facecolor: Any = None,
        edgecolor: Any = None,
        ec: Any = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: Any = 1.0,
        label: Any = None,
        labels: Any = None,
        tick_label: list[str] | None = None,
        zorder: int | None = None,
        hatch: Any = None,
        hatches: Any = None,
        stacked: bool = False,
        stack: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        absolute_width: bool | None = None,
        bar_labels: Any = None,
        bar_labels_kw: Mapping[str, Any] | None = None,
        autoformat: bool = True,
        mean: bool = False,
        median: bool = False,
        means: bool = False,
        medians: bool = False,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> _ArtistList:
        """Draw vertical bars with optional dodging, stacking, error bars, and value labels.

        Parameters
        ----------
        x : array-like, optional
            Bar x positions or category labels.
        height : array-like, optional
            Bar heights (or 2D array for grouped/stacked bars).
        width : float, default 0.8
            Bar width in data units (or relative width when grouped).
        yerr : array-like, optional
            Symmetric or asymmetric vertical error bars.
        stacked, negpos : bool, default False
            Stack multiple series or color positive/negative bars distinctly.

        Returns
        -------
        _ArtistList
            Handle list for the drawn bar series.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.bar(["A", "B", "C"], [3.2, 4.8, 2.5], yerr=[0.3, 0.4, 0.2])
        """
        val_arg = height if height is not None else y
        ew = (
            edgewidth
            if edgewidth is not None
            else (linewidth if linewidth is not None else lw)
        )
        eff_fc = facecolor if facecolor is not None else fc
        if eff_fc is not None and (
            color is None
            or (isinstance(color, str) and color.strip().lower() == "none")
        ):
            eff_col = eff_fc
        else:
            eff_col = color if color is not None else eff_fc
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lbl = labels if labels is not None else label
        eff_hatch = hatch if hatch is not None else hatches
        eff_align = extra_kwargs.pop("align", "center")
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)

        # Statistical bar reduction (mean/median + boxpctiles/boxstd/barstds/barpctiles)
        bar_boxpctiles = extra_kwargs.pop(
            "boxpctiles", extra_kwargs.pop("boxpctile", None)
        )
        bar_boxstds = extra_kwargs.pop("boxstds", extra_kwargs.pop("boxstd", None))
        bar_barstds = extra_kwargs.pop("barstds", extra_kwargs.pop("barstd", None))
        bar_barpctiles = extra_kwargs.pop(
            "barpctiles", extra_kwargs.pop("barpctile", None)
        )
        bar_bars_flag = extra_kwargs.pop("bars", None)
        if bar_bars_flag is False:
            bar_barstds = None
            bar_barpctiles = None
        has_bar_stat = bool(mean or means or median or medians) or any(
            v is not None and v is not False
            for v in (bar_boxpctiles, bar_boxstds, bar_barstds, bar_barpctiles)
        )
        if has_bar_stat and data is None and hue is None and by is None:
            raw_vals = val_arg if val_arg is not None else x
            raw_pos = x if val_arg is not None else None
            arr_s = _to_float_array(raw_vals)
            if arr_s.ndim == 1:
                arr_2d = arr_s.reshape(-1, 1)
            elif arr_s.ndim == 2:
                arr_2d = arr_s
            else:
                arr_2d = arr_s.reshape(arr_s.shape[0], -1)
            n_cols = arr_2d.shape[1]
            pos_s = (
                np.asarray(raw_pos, dtype=np.float64).ravel()
                if raw_pos is not None
                else np.arange(n_cols, dtype=np.float64)
            )
            use_med = bool(median or medians) or (
                not (mean or means)
                and any(
                    v is not None and v is not False
                    for v in (bar_boxpctiles, bar_barpctiles)
                )
            )
            centers = (
                np.nanmedian(arr_2d, axis=0) if use_med else np.nanmean(arr_2d, axis=0)
            )
            bar_w = (
                float(width) if (np.isscalar(width) and float(width) != 0.8) else 0.4
            )
            res = self._bar_impl(
                pos_arg=pos_s,
                val_arg=centers,
                width=bar_w,
                bottom=bottom,
                horizontal=False,
                data=None,
                hue=None,
                by=None,
                color=eff_col,
                edgecolor=eff_ec,
                edgewidth=ew,
                alpha=alpha,
                label=eff_lbl,
                tick_label=tick_label,
                zorder=zorder,
                hatch=eff_hatch,
                stacked=False,
                negpos=bool(negpos),
                negcolor=negcolor,
                poscolor=poscolor,
                call_colors=call_colors,
                absolute_width=True,
                bar_labels=bar_labels,
                bar_labels_kw=bar_labels_kw,
                align=eff_align,
                autoformat=autoformat,
            )
            self._draw_2d_stat_reduction(
                pos_s,
                arr_2d,
                means=bool(mean or means),
                medians=use_med,
                barstds=bar_barstds,
                boxstds=bar_boxstds,
                shadestds=None,
                fadestds=None,
                barpctiles=bar_barpctiles,
                boxpctiles=bar_boxpctiles,
                shadepctiles=None,
                fadepctiles=None,
                color="#000000",
                alpha=1.0,
                zorder=(zorder + 2) if zorder is not None else 4,
            )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            self.containers.append(res)
            return res

        res = self._bar_impl(
            pos_arg=x,
            val_arg=val_arg,
            width=width,
            bottom=bottom,
            horizontal=False,
            data=data,
            hue=hue,
            by=by,
            color=eff_col,
            edgecolor=eff_ec,
            edgewidth=ew,
            alpha=alpha,
            label=eff_lbl,
            tick_label=tick_label,
            zorder=zorder,
            hatch=eff_hatch,
            stacked=bool(stacked or stack),
            negpos=bool(negpos),
            negcolor=negcolor,
            poscolor=poscolor,
            call_colors=call_colors,
            absolute_width=absolute_width,
            bar_labels=bar_labels,
            bar_labels_kw=bar_labels_kw,
            align=eff_align,
            autoformat=autoformat,
        )
        if yerr is not None and hue is None and by is None and data is None:
            self._draw_bar_errorbars(
                x,
                val_arg,
                bottom,
                yerr,
                horizontal=False,
                ecolor=ecolor,
                elinewidth=elinewidth,
            )
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        self.containers.append(res)
        return res

    def barh(
        self,
        *args: Any,
        y: Any = None,
        width: Any = None,
        height: Any = None,
        left: Any = None,
        x: Any = None,
        xerr: Any = None,
        ecolor: str = "#22252A",
        elinewidth: float = 1.25,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fc: Any = None,
        facecolor: Any = None,
        edgecolor: Any = None,
        ec: Any = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: Any = 1.0,
        label: Any = None,
        labels: Any = None,
        tick_label: list[str] | None = None,
        zorder: int | None = None,
        hatch: Any = None,
        hatches: Any = None,
        stacked: bool = False,
        stack: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        absolute_width: bool | None = None,
        bar_labels: Any = None,
        bar_labels_kw: Mapping[str, Any] | None = None,
        autoformat: bool = True,
        mean: bool = False,
        median: bool = False,
        means: bool = False,
        medians: bool = False,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> _ArtistList:
        """Draw horizontal bars with optional dodging, stacking, error bars, and value labels.

        Parameters
        ----------
        *args : array-like or float
            Positional ``(y, width[, height[, left]])`` (Matplotlib style) or
            ``(y, vals)`` combined with scalar ``width=`` for bar thickness (UltraPlot style).
        y : array-like, optional
            Bar y positions or category labels.
        width : array-like or float, optional
            Bar lengths along the x-axis, or scalar bar thickness when ``(y, vals)``
            are passed positionally (UltraPlot compatibility).
        height : float, default 0.8
            Bar thickness along the y-axis.
        xerr : array-like, optional
            Horizontal error bar extents.
        stacked, negpos : bool, default False
            Stack multiple series or color positive/negative bars distinctly.

        Returns
        -------
        _ArtistList
            Handle list for the drawn bar series.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.barh(["Ctrl", "Treat"], [1.4, 2.9], xerr=[0.2, 0.3])
        """
        pos_arg = y
        val_arg = x
        bar_height = height
        bar_left = left

        if len(args) == 1:
            if pos_arg is None:
                pos_arg = args[0]
            elif val_arg is None and width is None:
                val_arg = args[0]
            else:
                raise TypeError(
                    "barh() got multiple values for positional argument 'y'"
                )
        elif len(args) == 2:
            if pos_arg is not None:
                raise TypeError(
                    "barh() got multiple values for positional argument 'y'"
                )
            pos_arg, val_arg = args[0], args[1]
            if width is not None:
                if bar_height is None:
                    bar_height = width
                else:
                    raise TypeError("barh() got multiple values for argument 'width'")
        elif len(args) == 3:
            if pos_arg is not None:
                raise TypeError(
                    "barh() got multiple values for positional argument 'y'"
                )
            if bar_height is not None:
                raise TypeError("barh() got multiple values for argument 'height'")
            pos_arg, val_arg, bar_height = args[0], args[1], args[2]
        elif len(args) == 4:
            if pos_arg is not None or bar_height is not None or bar_left is not None:
                raise TypeError("barh() got duplicate positional and keyword arguments")
            pos_arg, val_arg, bar_height, bar_left = args[0], args[1], args[2], args[3]
        elif len(args) > 4:
            raise TypeError(
                f"barh() expected at most 4 positional arguments, got {len(args)}"
            )

        if len(args) < 2 and width is not None:
            if (
                val_arg is not None
                and bar_height is None
                and np.isscalar(width)
                and not isinstance(width, (str, bytes))
            ):
                bar_height = width
            else:
                val_arg = width

        if bar_height is None:
            bar_height = 0.8

        ew = (
            edgewidth
            if edgewidth is not None
            else (linewidth if linewidth is not None else lw)
        )
        eff_fc = facecolor if facecolor is not None else fc
        if eff_fc is not None and (
            color is None
            or (isinstance(color, str) and color.strip().lower() == "none")
        ):
            eff_col = eff_fc
        else:
            eff_col = color if color is not None else eff_fc
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lbl = labels if labels is not None else label
        eff_hatch = hatch if hatch is not None else hatches
        eff_align = extra_kwargs.pop("align", "center")
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        res = self._bar_impl(
            pos_arg=pos_arg,
            val_arg=val_arg,
            width=bar_height,
            bottom=bar_left,
            horizontal=True,
            data=data,
            hue=hue,
            by=by,
            color=eff_col,
            edgecolor=eff_ec,
            edgewidth=ew,
            alpha=alpha,
            label=eff_lbl,
            tick_label=tick_label,
            zorder=zorder,
            hatch=eff_hatch,
            stacked=bool(stacked or stack),
            negpos=bool(negpos),
            negcolor=negcolor,
            poscolor=poscolor,
            call_colors=call_colors,
            absolute_width=absolute_width,
            bar_labels=bar_labels,
            bar_labels_kw=bar_labels_kw,
            align=eff_align,
            autoformat=autoformat,
        )
        if xerr is not None and hue is None and by is None and data is None:
            self._draw_bar_errorbars(
                pos_arg,
                val_arg,
                bar_left,
                xerr,
                horizontal=True,
                ecolor=ecolor,
                elinewidth=elinewidth,
            )
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return res

    def fill_between(
        self,
        x: Any = None,
        y1: Any = None,
        y2: Any = 0.0,
        *,
        where: Any = None,
        interpolate: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        stack: bool = False,
        stacked: bool = False,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        colors: Any = None,
        facecolor: Any = None,
        fc: Any = None,
        alpha: float | None = 0.35,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        step: str | None = None,
        label: Any = None,
        labels: Sequence[str] | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        zorder: int | None = None,
        hatch: str | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
    ) -> Axes:
        """Fill the shaded area between two curves ``(x, y1)`` and ``(x, y2)``.

        Parameters
        ----------
        x : array-like
            Shared x coordinates.
        y1, y2 : array-like or float
            Upper and lower y bounds (``y2`` defaults to ``0.0``).
        where : array-like of bool, optional
            Boolean mask restricting which intervals are shaded.
        negpos, stack : bool, default False
            Color regions by sign (``y1 >= y2`` vs ``y1 < y2``) or stack 2D columns.
        alpha : float, default 0.35
            Fill opacity.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.fill_between(x, y - err, y + err, alpha=0.25, label="95% CI")
        """
        # Support positional DataFrame/Dataset as first arg when hue/by or column names are used
        if (
            data is None
            and x is not None
            and (hue is not None or by is not None)
            and hasattr(x, "columns")
            and (hasattr(x, "iloc") or hasattr(x, "get_column"))
        ):
            data = x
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
            return self
        if color is None:
            eff_fc = facecolor if facecolor is not None else fc
            if eff_fc is not None:
                if (
                    isinstance(eff_fc, (tuple, list))
                    and len(eff_fc) in (3, 4)
                    and all(isinstance(v, (int, float, np.number)) for v in eff_fc)
                ):
                    color = rgba_to_hex(
                        tuple(float(v) for v in eff_fc[:3]), include_alpha=False
                    )
                    if len(eff_fc) == 4:
                        alpha = float(eff_fc[3])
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
                    col_labels = [str(c) for c in raw_y1.columns]
                else:
                    col_labels = [
                        str(eff_label) if (eff_label is not None and i == 0) else None
                        for i in range(n_cols)
                    ]

                if np.isscalar(y2):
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
                return _ArtistList(self, fb_handles)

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
            if np.isscalar(gy2):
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
                    if np.isscalar(gy2):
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
                        if np.isscalar(gy2):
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
        return fb_handle

    def pie(
        self,
        x: Any,
        *,
        explode: Any = None,
        labels: Sequence[str] | None = None,
        colors: Sequence[str] | None = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        edgecolor: str | None = None,
        ec: str | None = None,
        edgefix: Any = None,
        autopct: str | bool | None = None,
        startangle: float = 0.0,
        start_angle_deg: float | None = None,
        show_pct: bool | None = None,
        alpha: float = 1.0,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a pie chart from wedge `values` (auto-extracting `labels` from `pandas.Series.index`)."""
        eff_labels = labels
        if (
            eff_labels is None
            and hasattr(x, "index")
            and not isinstance(x, (list, tuple, np.ndarray))
        ):
            try:
                eff_labels = [str(v) for v in x.index]
            except Exception:
                eff_labels = None
        vals = np.asarray(x, dtype=np.float64)
        eff_colors = list(colors) if colors is not None else None
        if eff_colors is None and (cycle is not None or cycle_kw is not None):
            ckw = dict(cycle_kw) if cycle_kw else {}
            if "N" not in ckw and "samples" not in ckw:
                ckw["N"] = max(1, int(vals.size))
            eff_colors = Cycle(
                cycle if cycle is not None else rc["cycle"], **ckw
            ).colors
        ang = (
            float(start_angle_deg) if start_angle_deg is not None else float(startangle)
        )
        pct = bool(show_pct) if show_pct is not None else bool(autopct)
        _ = (edgecolor, ec, edgefix)
        self._handle.add_pie(
            self._id,
            vals,
            labels=list(eff_labels) if eff_labels is not None else None,
            colors=eff_colors,
            explode=np.asarray(explode, dtype=np.float64)
            if explode is not None
            else None,
            start_angle_deg=ang,
            show_pct=pct,
            alpha=float(alpha),
            zorder=zorder,
        )
        self._last_pie_data = {
            "values": vals.tolist(),
            "labels": list(eff_labels) if eff_labels is not None else None,
            "explode": np.asarray(explode, dtype=np.float64).tolist()
            if explode is not None
            else None,
            "start_angle_deg": ang,
        }
        return self

    def pie_label(
        self,
        labels: Sequence[str] | str | Callable[[float], str] | None = None,
        *,
        values: Any = None,
        fmt: str | Callable[[float], str] | None = None,
        autopct: str | Callable[[float], str] | None = None,
        distance: float = 0.62,
        labeldistance: float | None = None,
        startangle: float | None = None,
        explode: Any = None,
        color: str | None = None,
        fontsize: float | None = None,
        font_size: float | None = None,
        **text_kw: Any,
    ) -> Axes:
        """Annotate pie wedges at their mid-angles using `values`, `labels`, or `fmt`/`autopct`."""
        pie_meta = self._last_pie_data
        if pie_meta is None:
            try:
                doc = json.loads(self._handle.to_json())
                for ax_spec in doc.get("axes", ()):
                    if int(ax_spec.get("id", -1)) == self._id:
                        for ser in reversed(ax_spec.get("series") or []):
                            if isinstance(ser, dict) and "Pie" in ser:
                                p = ser["Pie"]
                                pie_meta = {
                                    "values": p.get("values", []),
                                    "labels": p.get("labels") or None,
                                    "explode": p.get("explode") or None,
                                    "start_angle_deg": float(
                                        p.get("start_angle_deg", 0.0)
                                    ),
                                }
                                break
                        break
            except Exception:
                pie_meta = None

        vals = (
            np.asarray(values, dtype=np.float64).ravel()
            if values is not None
            else (
                np.asarray(pie_meta["values"], dtype=np.float64).ravel()
                if pie_meta is not None
                else np.array([], dtype=np.float64)
            )
        )
        if vals.size == 0:
            raise ValueError(
                "pie_label() requires pie wedge values (call ax.pie(...) first or pass values=)"
            )

        pos_mask = np.isfinite(vals) & (vals > 0.0)
        total = float(np.sum(vals[pos_mask]))
        if total <= 0.0:
            return self

        eff_fmt = fmt if fmt is not None else autopct
        if isinstance(labels, str) or callable(labels):
            eff_fmt = labels
            lbl_seq: Sequence[str] | None = None
        else:
            lbl_seq = labels

        if (
            lbl_seq is None
            and eff_fmt is None
            and pie_meta is not None
            and pie_meta.get("labels")
        ):
            lbl_seq = pie_meta["labels"]

        eff_start = (
            float(startangle)
            if startangle is not None
            else (float(pie_meta["start_angle_deg"]) if pie_meta is not None else 0.0)
        )
        eff_exp = (
            np.asarray(explode, dtype=np.float64).ravel()
            if explode is not None
            else (
                np.asarray(pie_meta["explode"], dtype=np.float64).ravel()
                if (pie_meta is not None and pie_meta.get("explode"))
                else np.zeros(vals.size, dtype=np.float64)
            )
        )
        eff_dist = (
            float(labeldistance) if labeldistance is not None else float(distance)
        )
        has_pie_labels = bool(pie_meta is not None and pie_meta.get("labels"))
        base_r_frac = 0.34 if has_pie_labels else 0.42
        eff_fs = font_size if font_size is not None else fontsize

        cur_deg = eff_start
        for idx, val in enumerate(vals):
            if not np.isfinite(val) or val <= 0.0:
                continue
            frac = float(val) / total
            sweep_deg = frac * 360.0
            amid = math.radians(cur_deg + 0.5 * sweep_deg)
            cur_deg += sweep_deg

            exp_d = (
                float(eff_exp[idx])
                if idx < eff_exp.size
                and np.isfinite(eff_exp[idx])
                and eff_exp[idx] > 0.0
                else 0.0
            )
            r_tot = (exp_d + eff_dist) * base_r_frac
            tx = 0.5 + r_tot * math.cos(amid)
            ty = 0.5 + r_tot * math.sin(amid)

            if lbl_seq is not None and idx < len(lbl_seq):
                text_str = str(lbl_seq[idx])
            elif eff_fmt is not None:
                pct = frac * 100.0
                if callable(eff_fmt):
                    text_str = str(eff_fmt(pct))
                elif "{" in eff_fmt:
                    text_str = eff_fmt.format(pct)
                elif "%" in eff_fmt:
                    text_str = eff_fmt % pct
                else:
                    text_str = format(pct, eff_fmt)
            else:
                text_str = f"{frac * 100.0:.1f}%"

            self.text(
                tx,
                ty,
                text_str,
                color=color,
                fontsize=eff_fs,
                ha="center",
                in_axes_fraction=True,
                **text_kw,
            )
        return self

    def stackplot(
        self,
        x: Any,
        *args: Any,
        labels: Sequence[str] | None = None,
        colors: Sequence[str] | None = None,
        baseline: str = "zero",
        alpha: float = 0.85,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a stacked area plot via cumulative `fill_between` layers."""
        if len(args) == 0:
            raise ValueError("stackplot() requires at least one y array")
        if len(args) == 1:
            arr = np.asarray(args[0], dtype=np.float64)
            if arr.ndim == 2:
                ys = [arr[i] for i in range(arr.shape[0])]
            else:
                ys = [np.ravel(arr)]
        else:
            ys = [np.asarray(a, dtype=np.float64).ravel() for a in args]

        x_num, x_cats, x_dt = to_numeric_or_categorical(x)
        self._apply_auto_axis_types(x_cats, None, x_dt, False)

        y_stack = np.vstack(ys)
        n_layers, n_pts = y_stack.shape
        if x_num.size != n_pts:
            raise ValueError(
                f"stackplot() x length ({x_num.size}) != y length ({n_pts})"
            )

        base_mode = baseline.strip().lower()
        if base_mode == "zero":
            first_line = np.zeros(n_pts, dtype=np.float64)
        elif base_mode == "sym":
            first_line = -0.5 * np.sum(y_stack, axis=0)
        elif base_mode == "wiggle":
            total = np.sum(y_stack, axis=0)
            m = n_layers
            weighted = np.zeros(n_pts, dtype=np.float64)
            for i in range(m):
                weighted += (m - i) * y_stack[i]
            first_line = -weighted / (m + 1.0)
        else:
            raise ValueError(f"Unknown stackplot baseline: {baseline!r}")

        cum = first_line.copy()
        lbl_list = list(labels) if labels is not None else [None] * n_layers
        col_list = list(colors) if colors is not None else [None] * n_layers

        for i in range(n_layers):
            next_cum = cum + y_stack[i]
            self._handle.add_fill_between(
                self._id,
                x_num,
                cum,
                y2=next_cum,
                color=col_list[i] if i < len(col_list) else None,
                alpha=float(alpha),
                edgecolor=edgecolor,
                edgewidth=edgewidth,
                label=lbl_list[i] if i < len(lbl_list) else None,
                zorder=zorder,
            )
            cum = next_cum
        return self

    def axhspan(
        self,
        ymin: Any,
        ymax: Any,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        color: str | None = None,
        facecolor: str | None = None,
        fc: str | None = None,
        alpha: float = 0.25,
        edgecolor: str | None = None,
        ec: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        label: str | None = None,
        hatch: str | None = None,
        zorder: int | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Add a horizontal shaded rectangle across the axes."""
        if _mp_data.is_datetime_scalar(ymin) or _mp_data.is_datetime_scalar(ymax):
            self._is_datetime_y = True
        eff_col = (
            color if color is not None else (facecolor if facecolor is not None else fc)
        )
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lw = linewidth if linewidth is not None else lw
        if eff_lw is not None and float(eff_lw) <= 0.0:
            eff_ec = "none"
        self._handle.add_hspan(
            self._id,
            _mp_data.coerce_coord_scalar(ymin),
            _mp_data.coerce_coord_scalar(ymax),
            xmin_frac=float(xmin),
            xmax_frac=float(xmax),
            color=_coerce_single_color(eff_col),
            alpha=float(alpha),
            edgecolor=_coerce_single_color(eff_ec),
            linewidth=None if eff_lw is None else float(eff_lw),
            label=label,
            hatch=hatch,
            zorder=None if zorder is None else int(round(float(zorder))),
        )
        return self

    def axvspan(
        self,
        xmin: Any,
        xmax: Any,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        color: str | None = None,
        facecolor: str | None = None,
        fc: str | None = None,
        alpha: float = 0.25,
        edgecolor: str | None = None,
        ec: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        label: str | None = None,
        hatch: str | None = None,
        zorder: int | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        """Add a vertical shaded rectangle across the axes."""
        if _mp_data.is_datetime_scalar(xmin) or _mp_data.is_datetime_scalar(xmax):
            self._is_datetime_x = True
        eff_col = (
            color if color is not None else (facecolor if facecolor is not None else fc)
        )
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lw = linewidth if linewidth is not None else lw
        if eff_lw is not None and float(eff_lw) <= 0.0:
            eff_ec = "none"
        self._handle.add_vspan(
            self._id,
            _mp_data.coerce_coord_scalar(xmin),
            _mp_data.coerce_coord_scalar(xmax),
            ymin_frac=float(ymin),
            ymax_frac=float(ymax),
            color=_coerce_single_color(eff_col),
            alpha=float(alpha),
            edgecolor=_coerce_single_color(eff_ec),
            linewidth=None if eff_lw is None else float(eff_lw),
            label=label,
            hatch=hatch,
            zorder=None if zorder is None else int(round(float(zorder))),
        )
        return self

    def area(self, x: Any, y: Any = None, y2: Any = 0.0, **kwargs: Any) -> Any:
        """Draw a vertical filled area plot."""
        if "stack" in kwargs and "stacked" not in kwargs:
            kwargs["stacked"] = kwargs.pop("stack")
        kwargs.pop("lw", None)
        kwargs.pop("linewidth", None)
        legend = kwargs.pop("legend", None)
        legend_kw = kwargs.pop("legend_kw", None)
        colorbar = kwargs.pop("colorbar", None)
        colorbar_kw = kwargs.pop("colorbar_kw", None)
        if y is None:
            y = x
            y_probe = np.asarray(y)
            x = np.arange(
                y_probe.shape[0] if y_probe.ndim >= 1 else 1, dtype=np.float64
            )
        res = _plot_types.area(self, x, y, y2=y2, **kwargs)
        if legend is not None or colorbar is not None:
            self._maybe_add_guides(
                res if isinstance(res, Mappable) else None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
        return res

    def areax(self, y: Any, x: Any = None, x2: Any = 0.0, **kwargs: Any) -> Any:
        """Draw a horizontal filled area plot."""
        if "stack" in kwargs and "stacked" not in kwargs:
            kwargs["stacked"] = kwargs.pop("stack")
        kwargs.pop("lw", None)
        kwargs.pop("linewidth", None)
        legend = kwargs.pop("legend", None)
        legend_kw = kwargs.pop("legend_kw", None)
        colorbar = kwargs.pop("colorbar", None)
        colorbar_kw = kwargs.pop("colorbar_kw", None)
        if x is None:
            x = y
            x_probe = np.asarray(x)
            y = np.arange(
                x_probe.shape[0] if x_probe.ndim >= 1 else 1, dtype=np.float64
            )
        res = _plot_types.areax(self, y, x, x2=x2, **kwargs)
        if legend is not None or colorbar is not None:
            self._maybe_add_guides(
                res if isinstance(res, Mappable) else None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
        return res

    def fill_betweenx(
        self,
        y: Any,
        x1: Any = None,
        x2: Any = 0.0,
        *,
        stack: bool = False,
        stacked: bool = False,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Fill the horizontal area between curves `(x1, y)` and `(x2, y)`, supporting 2D `stack=True` and guide kwargs."""
        from . import extra_plots as _extra_plots

        eff_fc = kwargs.pop("facecolor", kwargs.pop("fc", None))
        if eff_fc is not None and "color" not in kwargs:
            if (
                isinstance(eff_fc, (tuple, list))
                and len(eff_fc) in (3, 4)
                and all(isinstance(v, (int, float, np.number)) for v in eff_fc)
            ):
                kwargs["color"] = rgba_to_hex(
                    tuple(float(v) for v in eff_fc[:3]), include_alpha=False
                )
                if len(eff_fc) == 4 and "alpha" not in kwargs:
                    kwargs["alpha"] = float(eff_fc[3])
            else:
                kwargs["color"] = eff_fc
        if kwargs.get("alpha") is None and "alpha" in kwargs:
            kwargs["alpha"] = 0.35

        raw_x1 = x1
        if raw_x1 is None:
            raw_x1 = y
            probe = np.asarray(raw_x1)
            n_y = probe.shape[0] if probe.ndim >= 1 else 1
            y = np.arange(n_y, dtype=np.float64)

        x1_probe = np.asarray(raw_x1)
        is_stacked = bool(stack or stacked)
        if x1_probe.ndim == 2:
            y_num, y_cats, y_dt = to_numeric_or_categorical(y)
            self._apply_auto_axis_types(None, y_cats, False, y_dt)
            x_2d = np.asarray(x1_probe, dtype=np.float64)
            mat = (
                x_2d
                if x_2d.shape[0] == y_num.size
                else (x_2d.T if x_2d.shape[1] == y_num.size else x_2d)
            )
            n_cols = mat.shape[1]
            call_colors = self._resolve_call_cycle(cycle, cycle_kw)
            colors_arg = kwargs.pop("colors", None)
            color_arg = kwargs.pop("color", None)
            if call_colors is None and colors_arg is not None:
                call_colors = (
                    [colors_arg]
                    if isinstance(colors_arg, str)
                    else [str(c) for c in colors_arg]
                )
            if call_colors is None and isinstance(color_arg, (list, tuple)):
                call_colors = [str(c) for c in color_arg]
            if call_colors is None:
                cyc = Cycle(rc["cycle"])
                call_colors = [cyc.color_at(i) for i in range(max(1, n_cols))]

            eff_label = kwargs.pop("labels", kwargs.pop("label", None))
            if isinstance(eff_label, (list, tuple)):
                col_labels = [str(l) if l is not None else None for l in eff_label]
            elif hasattr(raw_x1, "columns") and eff_label is None:
                col_labels = [str(c) for c in raw_x1.columns]
            else:
                col_labels = [
                    str(eff_label) if (eff_label is not None and i == 0) else None
                    for i in range(n_cols)
                ]

            if np.isscalar(x2):
                base = np.full(y_num.size, float(x2), dtype=np.float64)
            else:
                x2_num, _, _ = to_numeric_or_categorical(x2)
                base = np.broadcast_to(
                    np.asarray(x2_num, dtype=np.float64), (y_num.size,)
                ).copy()

            cum = base.copy()
            single_color = color_arg if isinstance(color_arg, str) else None
            for col_idx in range(n_cols):
                col_vals = mat[:, col_idx]
                if is_stacked:
                    x_low = cum.copy()
                    cum = cum + col_vals
                    x_high = cum.copy()
                else:
                    x_low = base
                    x_high = col_vals
                col_color = (
                    single_color
                    if single_color is not None
                    else call_colors[col_idx % len(call_colors)]
                )
                col_lbl = col_labels[col_idx] if col_idx < len(col_labels) else None
                _extra_plots.fill_betweenx(
                    self,
                    y_num,
                    x_high,
                    x2=x_low,
                    color=col_color,
                    label=col_lbl,
                    **kwargs,
                )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return self

        _extra_plots.fill_betweenx(self, y, raw_x1, x2=x2, **kwargs)
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return self

    def bar_label(self, xs: Any, heights: Any, **kwargs: Any) -> Axes:
        """Annotate bar heights/values above or beside bars."""
        from . import extra_plots as _extra_plots

        return _extra_plots.bar_label(self, xs, heights, **kwargs)

    def broken_barh(self, xranges: Any, yrange: Any, **kwargs: Any) -> Axes:
        """Draw a horizontal sequence of disjoint rectangular bars."""
        from . import extra_plots as _extra_plots

        return _extra_plots.broken_barh(self, xranges, yrange, **kwargs)

    def fill(self, *args: Any, **kwargs: Any) -> Axes:
        """Plot filled polygons from `(x, y, ...)` (or `(t, l, r, ...)` on ternary axes) coordinate sequences."""
        from . import extra_plots as _extra_plots

        if self._is_ternary and len(args) >= 3 and not isinstance(args[2], str):
            tx, ty = self._project_ternary(args[0], args[1], args[2])
            args = (tx, ty, *args[3:])
        return _extra_plots.fill(self, *args, **kwargs)
