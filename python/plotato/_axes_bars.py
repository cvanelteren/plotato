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
        r"""Draw vertical bars with optional dodging, stacking, error bars, and value labels.

        Supports 1D arrays, multi-series 2D arrays, mappings, and DataFrames
        with automatic grouped dodging or cumulative stacking, positive/negative
        sign coloring, summary statistics (``mean``/``median``), and inline
        value annotations.

        Parameters
        ----------
        x : array-like, str, or None, optional
            Bar center positions or category labels along the x-axis (or column
            name when ``data`` is supplied). Defaults to ``0, 1, ..., N - 1``.
        height : array-like, 2D array, str, or None, optional
            Bar heights (1D for a single series, 2D for grouped/stacked bars,
            or column name when ``data`` is provided).
        width : float or array-like, default 0.8
            Bar width in data units (or total cluster width when dodging
            multiple series).
        bottom : float or array-like or None, optional
            Baseline y-coordinate(s) from which vertical bars start (defaults
            to ``0.0``).
        y : array-like or str or None, optional
            Alias for ``height`` (or DataFrame y-column name).
        yerr : float or array-like or None, optional
            Symmetric ``(N,)`` or asymmetric ``(2, N)`` vertical error bar
            extents drawn atop each bar.
        ecolor : str, default '#22252A'
            Stroke color for error bar whiskers and caps.
        elinewidth : float, default 1.25
            Stroke width in points for error bars.
        data : DataFrame or mapping of str to array-like, optional
            Tabular container from which ``x``, ``height``/``y``, ``hue``, and
            ``by`` column names are resolved.
        hue : str or array-like or None, optional
            Grouping variable (column name or 1D sequence) splitting bars into
            dodged or stacked color-coded series.
        by : str or array-like or None, optional
            Alias for ``hue`` specifying the categorical grouping variable.
        color : str, sequence of str, or Cycle, optional
            Fill color or per-bar/per-series color palette (takes precedence
            over default cycle).
        fc : str, sequence of str, or None, optional
            Short alias for ``facecolor`` specifying bar fill color(s).
        facecolor : str, sequence of str, or None, optional
            Explicit bar fill color(s) overriding ``color`` when set.
        edgecolor : str, sequence of str, or None, optional
            Bar border stroke color (overridden by ``ec`` when provided).
        ec : str, sequence of str, or None, optional
            Short alias for ``edgecolor`` specifying bar border stroke color(s).
        edgewidth : float or None, optional
            Bar border stroke width in points.
        linewidth : float or None, optional
            Alias for ``edgewidth`` specifying bar outline width in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        alpha : float or sequence of float, default 1.0
            Fill opacity in ``[0, 1]`` (scalar or per-series values).
        label : str or sequence of str or None, optional
            Legend label for a single series (or sequence for multi-series).
        labels : sequence of str or None, optional
            Explicit per-series legend labels overriding ``label``.
        tick_label : list of str or None, optional
            Explicit x-axis category tick labels replacing numeric positions.
        zorder : int or None, optional
            Drawing order controlling layering relative to other artists.
        hatch : str or sequence of str or None, optional
            Hatching pattern (e.g. ``'///'``, ``'xx'``) applied to bar fills.
        hatches : sequence of str or None, optional
            Per-series hatching pattern sequence overriding ``hatch``.
        stacked : bool, default False
            If ``True``, stack multi-series bars cumulatively instead of
            dodging side by side.
        stack : bool, default False
            Alias enabling cumulative bar stacking (equivalent to ``stacked``).
        negpos : bool, default False
            If ``True``, color bars with height ``>= 0`` using ``poscolor`` and
            bars with height ``< 0`` using ``negcolor``.
        negcolor : str or None, optional
            Fill color for negative bars when ``negpos=True``.
        poscolor : str or None, optional
            Fill color for non-negative bars when ``negpos=True``.
        absolute_width : bool or None, optional
            If ``True``, interpret ``width`` in exact data units rather than
            scaling relative to category spacing.
        bar_labels : bool, str, sequence, or callable, optional
            Automatically annotate bar heights (``True``, a format string like
            ``'{:.1f}'``, explicit label list, or formatter callable).
        bar_labels_kw : mapping of str to Any, optional
            Extra keyword arguments forwarded to bar label rendering (such as
            ``fontsize``, ``padding``, ``color``).
        autoformat : bool, default True
            Automatically apply DataFrame/Series axis labels and category ticks
            when tabular data is supplied.
        mean : bool, default False
            Aggregate 2D/grouped observations by column mean with optional
            dispersion bars.
        median : bool, default False
            Aggregate 2D/grouped observations by column median.
        means : bool, default False
            Alias for ``mean`` enabling column-wise mean aggregation.
        medians : bool, default False
            Alias for ``median`` enabling column-wise median aggregation.
        cycle : str, sequence of str, or Cycle, optional
            Custom property/color cycle applied to multi-series bars.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing ``cycle``.
        colorbar : bool, str, or None, optional
            Optional colorbar placement directive (e.g. ``'r'``, ``'b'``).
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **extra_kwargs : Any
            Additional UltraPlot/Matplotlib bar styling keyword arguments.

        Returns
        -------
        _ArtistList
            List-like handle container for the drawn bar series.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> catalysts = ["Pt/C", "Pd/C", "IrO2", "RuO2", "NiFe"]
        >>> activity = np.array([3.2, 4.8, 5.4, 4.1, 6.2])
        >>> sem = np.array([0.28, 0.35, 0.42, 0.31, 0.38])
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
        >>> ax.bar(catalysts, activity, yerr=sem, color="#0f766e", bar_labels="{:.1f}")
        >>> ax.format(ylabel="Specific activity ($j_s$, mA/cm$^2$)", title="OER Catalyst Benchmark")
        >>> fig.save("bar_catalyst_benchmark.svg")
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
        r"""Draw horizontal bars with optional dodging, stacking, error bars, and value labels.

        Horizontal counterpart to :meth:`bar`, accepting either Matplotlib
        ``(y, width[, height[, left]])`` positional arguments or UltraPlot
        ``(y, values, width=thickness)`` syntax.

        Parameters
        ----------
        *args : Any
            Positional ``(y, width[, height[, left]])`` (Matplotlib style) or
            ``(y, values)`` paired with scalar ``width=`` for bar thickness
            (UltraPlot style).
        y : array-like, str, or None, optional
            Bar center coordinates or category labels along the y-axis (or
            column name when ``data`` is supplied).
        width : array-like, float, str, or None, optional
            Bar lengths along the x-axis (1D or 2D), or scalar bar thickness
            when ``(y, values)`` are passed positionally.
        height : float or array-like or None, optional
            Bar thickness along the y-axis (defaults to ``0.8``).
        left : float or array-like or None, optional
            Baseline x-coordinate(s) from which horizontal bars extend
            (defaults to ``0.0``).
        x : array-like or str or None, optional
            Alias for horizontal bar lengths (or DataFrame x-column name).
        xerr : float or array-like or None, optional
            Symmetric ``(N,)`` or asymmetric ``(2, N)`` horizontal error bar
            extents drawn at each bar tip.
        ecolor : str, default '#22252A'
            Stroke color for horizontal error bars.
        elinewidth : float, default 1.25
            Stroke width in points for horizontal error bars.
        data : DataFrame or mapping of str to array-like, optional
            Tabular container from which column-name arguments are resolved.
        hue : str or array-like or None, optional
            Grouping variable splitting bars into dodged or stacked series.
        by : str or array-like or None, optional
            Alias for ``hue`` specifying the categorical grouping variable.
        color : str, sequence of str, or Cycle, optional
            Fill color or per-bar/per-series color palette.
        fc : str, sequence of str, or None, optional
            Short alias for ``facecolor`` specifying bar fill color(s).
        facecolor : str, sequence of str, or None, optional
            Explicit bar fill color(s) overriding ``color`` when set.
        edgecolor : str, sequence of str, or None, optional
            Bar outline stroke color (overridden by ``ec``).
        ec : str, sequence of str, or None, optional
            Short alias for ``edgecolor`` specifying bar outline color(s).
        edgewidth : float or None, optional
            Bar outline stroke width in points.
        linewidth : float or None, optional
            Alias for ``edgewidth`` in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        alpha : float or sequence of float, default 1.0
            Fill opacity in ``[0, 1]`` (scalar or per-series values).
        label : str or sequence of str or None, optional
            Legend label(s) for single or multi-series horizontal bars.
        labels : sequence of str or None, optional
            Explicit per-series legend labels overriding ``label``.
        tick_label : list of str or None, optional
            Explicit y-axis category tick labels.
        zorder : int or None, optional
            Drawing order relative to other artists.
        hatch : str or sequence of str or None, optional
            Hatching pattern (e.g. ``'///'``, ``'xx'``) applied to bar fills.
        hatches : sequence of str or None, optional
            Per-series hatching pattern sequence overriding ``hatch``.
        stacked : bool, default False
            If ``True``, stack multi-series horizontal bars cumulatively.
        stack : bool, default False
            Alias enabling cumulative horizontal stacking.
        negpos : bool, default False
            If ``True``, color non-negative bars with ``poscolor`` and negative
            bars with ``negcolor``.
        negcolor : str or None, optional
            Fill color for negative bars when ``negpos=True``.
        poscolor : str or None, optional
            Fill color for non-negative bars when ``negpos=True``.
        absolute_width : bool or None, optional
            If ``True``, interpret bar thickness strictly in data units.
        bar_labels : bool, str, sequence, or callable, optional
            Annotate bar values beyond each bar tip (``True``, format string,
            sequence, or callable).
        bar_labels_kw : mapping of str to Any, optional
            Extra keyword arguments forwarded to bar label annotations.
        autoformat : bool, default True
            Automatically apply DataFrame/Series axis labels and category ticks.
        mean : bool, default False
            Aggregate 2D/grouped observations by group mean.
        median : bool, default False
            Aggregate 2D/grouped observations by group median.
        means : bool, default False
            Alias for ``mean`` enabling group mean aggregation.
        medians : bool, default False
            Alias for ``median`` enabling group median aggregation.
        cycle : str, sequence of str, or Cycle, optional
            Custom color cycle applied to multi-series horizontal bars.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing ``cycle``.
        colorbar : bool, str, or None, optional
            Optional colorbar placement directive (e.g. ``'r'``, ``'b'``).
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'lr'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **extra_kwargs : Any
            Additional UltraPlot/Matplotlib horizontal bar styling arguments.

        Returns
        -------
        _ArtistList
            List-like handle container for the drawn horizontal bar series.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> solvers = ["CG", "GMRES", "BiCGSTAB", "AMG", "Direct LU"]
        >>> speedup = np.array([2.4, 3.8, 3.1, 7.6, 5.2])
        >>> err = np.array([0.2, 0.3, 0.25, 0.45, 0.35])
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
        >>> ax.barh(solvers, speedup, xerr=err, color="#1d4ed8", bar_labels="{:.1f}x")
        >>> ax.format(xlabel="Relative speedup ($S$)", title="Linear Solver Scaling")
        >>> fig.save("barh_solver_speedup.svg")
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
        zorder : int or None, optional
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
        r"""Draw a pie chart from wedge magnitudes with optional explode and percentage labels.

        Automatically extracts slice labels from ``pandas.Series.index`` or
        dict keys when ``labels`` is omitted, and renders crisp circular wedges
        with optional exploded offsets and inline percentage annotations.

        Parameters
        ----------
        x : 1D array-like, Series, or mapping of str to float
            Non-negative wedge magnitudes (normalized internally to sum to
            ``1.0``). When a ``pandas.Series`` or mapping is passed, its
            index/keys populate default ``labels``.
        explode : sequence of float or None, optional
            Radial outward fraction for each wedge (e.g. ``[0.0, 0.08, 0.0]``
            to emphasize the second slice).
        labels : sequence of str or None, optional
            Outer labels for each wedge matching the length of ``x``.
        colors : sequence of str or None, optional
            Explicit per-wedge fill colors; defaults to ``cycle`` or the active
            property cycle.
        cycle : str, sequence of str, or Cycle, optional
            Custom color cycle used when ``colors`` is ``None``.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing ``cycle``.
        edgecolor : str or None, optional
            Wedge border stroke color (overridden by ``ec``).
        ec : str or None, optional
            Short alias overriding ``edgecolor``.
        edgefix : float, bool, or None, optional
            Optional anti-aliasing/edge seam adjustment parameter for wedge
            borders.
        autopct : str, bool, or None, optional
            Enable percentage annotations inside each wedge (``True`` or a
            format string such as ``'%1.1f%%'``).
        startangle : float, default 0.0
            Counter-clockwise starting angle in degrees from the positive
            x-axis for the first wedge.
        start_angle_deg : float or None, optional
            Alias overriding ``startangle`` in degrees when provided.
        show_pct : bool or None, optional
            Explicit toggle enabling or disabling percentage text on wedges.
        alpha : float, default 1.0
            Wedge fill opacity in ``[0, 1]``.
        zorder : int or None, optional
            Drawing order relative to other artists.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> sources = ["Nuclear", "Hydro", "Wind", "Solar", "Thermal"]
        >>> share = [24.0, 19.0, 22.0, 17.0, 18.0]
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.6)
        >>> ax.pie(
        ...     share, labels=sources, explode=[0.0, 0.0, 0.06, 0.0, 0.0],
        ...     autopct="%1.1f%%", startangle=90.0, edgecolor="#FFFFFF",
        ... )
        >>> ax.format(title="Annual Electricity Generation Share")
        >>> fig.save("pie_energy_share.svg")
        """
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
        r"""Annotate pie wedges at their mid-angles using explicit labels or formatted values.

        Reads stored wedge geometry from the most recent :meth:`pie` call on
        this axes (or uses explicit ``values``) and places centered annotations
        at radial fraction ``distance``.

        Parameters
        ----------
        labels : sequence of str, str, callable, or None, optional
            Explicit per-wedge label strings, a format string, or a callable
            ``(val) -> str``.
        values : 1D array-like or None, optional
            Explicit wedge magnitudes overriding those recorded from the last
            :meth:`pie` call.
        fmt : str, callable, or None, optional
            Format specification (e.g. ``'{:.1f}%'`` or ``'%.1f%%'``) or
            callable formatting each wedge value.
        autopct : str, callable, or None, optional
            Matplotlib-style percentage format string or callable (e.g.
            ``'%1.1f%%'``) applied to wedge percentages.
        distance : float, default 0.62
            Radial placement fraction from pie center (``0.0``) to outer rim
            (``1.0``).
        labeldistance : float or None, optional
            Alias overriding ``distance`` when provided.
        startangle : float or None, optional
            Override starting angle in degrees if computing wedge geometry
            independently from :meth:`pie`.
        explode : sequence of float or None, optional
            Per-wedge radial explode offsets matching the pie chart so labels
            shift together with exploded slices.
        color : str or None, optional
            Text color string (defaults to contrasting dark/light ink).
        fontsize : float or None, optional
            Font size in points for wedge annotations.
        font_size : float or None, optional
            Alias for ``fontsize`` in points.
        **text_kw : Any
            Additional text styling keyword arguments forwarded to
            ``self.text()``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> shares = [38.0, 27.0, 21.0, 14.0]
        >>> names = ["Compute", "Memory", "Network", "Storage"]
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.6)
        >>> ax.pie(shares, labels=names, startangle=90.0, edgecolor="#FFFFFF")
        >>> ax.pie_label(autopct="%1.0f%%", distance=0.62, color="#FFFFFF", fontsize=8.5)
        >>> ax.format(title="Cluster Power Breakdown")
        >>> fig.save("pie_label_cluster_power.svg")
        """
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
        r"""Draw a stacked area chart via cumulative ``fill_between`` layers.

        Stacks multiple non-negative series vertically above a selectable
        baseline (``'zero'``, ``'sym'``, ``'wiggle'``, or ``'weighted_wiggle'``
        streamgraph layout).

        Parameters
        ----------
        x : 1D array-like
            Shared x-coordinates of length ``N`` along the horizontal axis.
        *args : Any
            Either a single 2D array of shape ``(M, N)`` or ``M`` separate 1D
            arrays of length ``N`` giving each stacked layer's thickness.
        labels : sequence of str or None, optional
            Legend labels for each of the ``M`` stacked layers.
        colors : sequence of str or None, optional
            Per-layer fill colors; defaults to the active property cycle.
        baseline : {'zero', 'sym', 'wiggle', 'weighted_wiggle'}, default 'zero'
            Baseline alignment method (``'zero'`` stacks from ``y = 0``;
            ``'sym'`` centers symmetrically around zero; ``'wiggle'`` and
            ``'weighted_wiggle'`` minimize slope for streamgraphs).
        alpha : float, default 0.85
            Fill opacity of stacked polygons in ``[0, 1]``.
        edgecolor : str or None, optional
            Outline stroke color separating adjacent stacked layers.
        edgewidth : float or None, optional
            Outline stroke width in points.
        zorder : int or None, optional
            Drawing order relative to other artists.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> hours = np.linspace(0.0, 24.0, 49)
        >>> base = 40.0 + 4.0 * np.sin(hours / 24.0 * 2.0 * np.pi)
        >>> solar = np.maximum(0.0, 35.0 * np.sin((hours - 6.0) / 12.0 * np.pi))
        >>> wind = 18.0 + 6.0 * np.cos(hours / 12.0 * np.pi)
        >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.8)
        >>> ax.stackplot(hours, base, wind, solar, labels=["Baseload", "Wind", "Solar"], alpha=0.85)
        >>> ax.format(xlabel="Local time ($t$, h)", ylabel="Generation ($P$, GW)")
        >>> ax.legend(loc="ul")
        >>> fig.save("stackplot_diurnal_load.svg")
        """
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
        r"""Add a horizontal shaded reference band across ``[ymin, ymax]``.

        Draws a semi-transparent horizontal span covering data y-values from
        ``ymin`` to ``ymax`` and normalized axes x-fraction ``[xmin, xmax]``.

        Parameters
        ----------
        ymin : float or datetime-like
            Lower vertical boundary of the shaded band in data coordinates.
        ymax : float or datetime-like
            Upper vertical boundary of the shaded band in data coordinates.
        xmin : float, default 0.0
            Left extent in normalized axes coordinates ``[0, 1]``.
        xmax : float, default 1.0
            Right extent in normalized axes coordinates ``[0, 1]``.
        color : str or None, optional
            Fill color string (used when ``facecolor`` and ``fc`` are ``None``).
        facecolor : str or None, optional
            Explicit fill color overriding ``color``.
        fc : str or None, optional
            Short alias for ``facecolor``.
        alpha : float, default 0.25
            Fill opacity in ``[0, 1]``.
        edgecolor : str or None, optional
            Border outline color (overridden by ``ec``).
        ec : str or None, optional
            Short alias for ``edgecolor``.
        linewidth : float or None, optional
            Border outline width in points (overridden by ``lw``).
        lw : float or None, optional
            Short alias for ``linewidth``.
        label : str or None, optional
            Legend label for the shaded reference band.
        hatch : str or None, optional
            Hatching pattern string applied to the span interior.
        zorder : int or None, optional
            Drawing order relative to other artists.
        clip_on : bool or None, optional
            Optional clipping flag for Matplotlib API compatibility.
        **extra_kwargs : Any
            Additional styling keyword arguments forwarded to span rendering.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 24.0, 100)
        >>> temp = 21.5 + 2.8 * np.sin(0.4 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.axhspan(20.0, 23.0, color="#10b981", alpha=0.22, label="Target band")
        >>> ax.plot(t, temp, color="#0f172a", linewidth=1.8, label="Sensor")
        >>> ax.format(xlabel="Time ($t$, h)", ylabel="Temperature ($T$, C)")
        >>> ax.legend(loc="ur")
        >>> fig.save("axhspan_target_band.svg")
        """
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
        r"""Add a vertical shaded reference band across ``[xmin, xmax]``.

        Draws a semi-transparent vertical span covering data x-values from
        ``xmin`` to ``xmax`` and normalized axes y-fraction ``[ymin, ymax]``.

        Parameters
        ----------
        xmin : float or datetime-like
            Left horizontal boundary of the shaded band in data coordinates.
        xmax : float or datetime-like
            Right horizontal boundary of the shaded band in data coordinates.
        ymin : float, default 0.0
            Bottom extent in normalized axes coordinates ``[0, 1]``.
        ymax : float, default 1.0
            Top extent in normalized axes coordinates ``[0, 1]``.
        color : str or None, optional
            Fill color string (used when ``facecolor`` and ``fc`` are ``None``).
        facecolor : str or None, optional
            Explicit fill color overriding ``color``.
        fc : str or None, optional
            Short alias for ``facecolor``.
        alpha : float, default 0.25
            Fill opacity in ``[0, 1]``.
        edgecolor : str or None, optional
            Border outline color (overridden by ``ec``).
        ec : str or None, optional
            Short alias for ``edgecolor``.
        linewidth : float or None, optional
            Border outline width in points (overridden by ``lw``).
        lw : float or None, optional
            Short alias for ``linewidth``.
        label : str or None, optional
            Legend label for the shaded time/domain window.
        hatch : str or None, optional
            Hatching pattern string applied to the span interior.
        zorder : int or None, optional
            Drawing order relative to other artists.
        clip_on : bool or None, optional
            Optional clipping flag for Matplotlib API compatibility.
        **extra_kwargs : Any
            Additional styling keyword arguments forwarded to span rendering.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 12.0, 120)
        >>> signal = 1.0 + 1.8 * np.exp(-0.5 * ((t - 5.5) / 1.1) ** 2)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.axvspan(4.0, 7.0, color="#f59e0b", alpha=0.22, label="Stimulus window")
        >>> ax.plot(t, signal, color="#1e3a8a", linewidth=1.8, label="Response")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Fluorescence ($\\Delta F/F$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("axvspan_stimulus_window.svg")
        """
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
        r"""Draw a vertical filled area plot between ``(x, y)`` and baseline ``y2``.

        Delegates to :func:`plotato.plot_types.area` with support for single
        1D series, multi-series 2D arrays/DataFrames, cumulative stacking,
        ``where`` masks, and ``negpos`` sign coloring.

        Parameters
        ----------
        x : array-like or 2D array or DataFrame
            1D x-coordinates (or y-values directly when ``y`` is ``None``).
        y : array-like, 2D array, mapping, or DataFrame, optional
            Upper curve values (1D, 2D, mapping, or DataFrame); when ``None``,
            ``x`` is used as ``y`` against integer indices.
        y2 : float or array-like, default 0.0
            Lower baseline scalar or 1D array broadcastable to ``x``.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.plot_types.area`,
            such as ``color``, ``colors``, ``alpha``, ``stacked``, ``negpos``,
            ``poscolor``, ``negcolor``, ``where``, ``line``, ``legend``.

        Returns
        -------
        Axes or list of LegendEntry
            Returns ``self`` for single-series calls or legend handles for
            multi-series fills.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 6.0, 100)
        >>> flux = np.exp(-0.35 * t) * np.cos(1.8 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.area(t, flux, y2=0.0, negpos=True, poscolor="#dc2626", negcolor="#2563eb", alpha=0.4)
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Heat flux ($q$, W/m$^2$)")
        >>> fig.save("ax_area_flux.svg")
        """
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
        r"""Draw a horizontal filled area plot between ``(x, y)`` and baseline ``x2``.

        Delegates to :func:`plotato.plot_types.areax` to fill horizontal bands
        along ``y``, supporting multi-series stacking, ``where`` masks, and
        ``negpos`` sign splitting.

        Parameters
        ----------
        y : array-like or 2D array or DataFrame
            1D y-coordinates (or x-values directly when ``x`` is ``None``).
        x : array-like, 2D array, mapping, or DataFrame, optional
            Horizontal curve values (1D, 2D, mapping, or DataFrame).
        x2 : float or array-like, default 0.0
            Horizontal reference baseline scalar or 1D array broadcastable to ``y``.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.plot_types.areax`,
            such as ``color``, ``colors``, ``alpha``, ``stacked``, ``negpos``,
            ``poscolor``, ``negcolor``, ``where``, ``line``, ``legend``.

        Returns
        -------
        Axes or list of LegendEntry
            Returns ``self`` for single-series calls or legend handles for
            multi-series fills.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> depth = np.linspace(0.0, 100.0, 90)
        >>> current = 0.8 * np.cos(depth / 32.0) * np.exp(-depth / 75.0)
        >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.6)
        >>> ax.areax(depth, current, x2=0.0, negpos=True, poscolor="#0f766e", negcolor="#b45309")
        >>> ax.format(xlabel="Velocity ($u$, m/s)", ylabel="Depth ($z$, m)", yreverse=True)
        >>> fig.save("ax_areax_current.svg")
        """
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
        r"""Fill the horizontal region between curves ``(x1, y)`` and ``(x2, y)``.

        Supports 1D curves, 2D stacked horizontal layers (``stack=True``),
        boolean ``where`` masks, ``negpos`` crossover coloring, and automatic
        legend/colorbar attachment.

        Parameters
        ----------
        y : 1D array-like
            Vertical y-coordinate array of length ``N`` along which the fill
            spans (or x1 values when ``x1`` is ``None``).
        x1 : array-like, 2D array, or None, optional
            First horizontal boundary curve(s) (1D or 2D array for stacking).
        x2 : float or array-like, default 0.0
            Second horizontal boundary curve (scalar or 1D array broadcastable
            to ``y``).
        stack : bool, default False
            If ``True``, cumulatively stack 2D ``x1`` series horizontally.
        stacked : bool, default False
            Alias for ``stack`` enabling cumulative horizontal stacking.
        cycle : str, sequence of str, or Cycle, optional
            Custom color cycle applied to multi-series horizontal fills.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building ``cycle``.
        colorbar : bool, str, or None, optional
            Optional colorbar directive forwarded to the axes guide helper.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'lr'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **kwargs : Any
            Additional styling options forwarded to
            :func:`plotato.extra_plots.fill_betweenx` (such as ``where``,
            ``negpos``, ``poscolor``, ``negcolor``, ``color``, ``alpha``,
            ``edgecolor``, ``hatch``, ``label``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> z = np.linspace(0.0, 15.0, 80)
        >>> mean_rh = 65.0 - 2.6 * z
        >>> std_rh = 8.0 + 0.3 * z
        >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.6)
        >>> ax.fill_betweenx(z, mean_rh - std_rh, mean_rh + std_rh, color="#2563eb", alpha=0.28)
        >>> ax.plot(mean_rh, z, color="#1e3a8a", linewidth=1.8)
        >>> ax.format(xlabel="Relative humidity ($\\mathrm{RH}$, %)", ylabel="Altitude ($z$, km)")
        >>> fig.save("ax_fill_betweenx_rh.svg")
        """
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
        r"""Annotate formatted numeric heights/values just outside vertical or horizontal bars.

        Convenience method delegating to :func:`plotato.extra_plots.bar_label`.

        Parameters
        ----------
        xs : 1D array-like
            Bar center positions along the category axis (x for vertical bars,
            y for horizontal bars).
        heights : 1D array-like
            Bar lengths/heights corresponding to each coordinate in ``xs``.
        **kwargs : Any
            Additional options forwarded to
            :func:`plotato.extra_plots.bar_label`, including ``fmt``,
            ``padding``, ``fontsize``, ``color``, and ``horizontal``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> pos = np.arange(4, dtype=float)
        >>> vals = np.array([18.4, 24.9, 31.2, 27.6])
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.6)
        >>> ax.bar(pos, vals, color="#0f766e")
        >>> ax.bar_label(pos, vals, fmt="{:.1f}%", fontsize=8.0)
        >>> ax.format(xticks=pos, xticklabels=["Q1", "Q2", "Q3", "Q4"], ylabel="Yield ($Y$, %)")
        >>> fig.save("ax_bar_label_yield.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.bar_label(self, xs, heights, **kwargs)

    def broken_barh(self, xranges: Any, yrange: Any, **kwargs: Any) -> Axes:
        r"""Draw a horizontal sequence of disjoint rectangular interval bars.

        Convenience method delegating to :func:`plotato.extra_plots.broken_barh`.

        Parameters
        ----------
        xranges : sequence of tuple of (float, float)
            Sequence of ``(x_start, x_width)`` pairs specifying each horizontal
            bar's start coordinate and positive extent.
        yrange : tuple of (float, float)
            Two-tuple ``(y_bottom, y_height)`` shared by all intervals in the
            row.
        **kwargs : Any
            Additional options forwarded to
            :func:`plotato.extra_plots.broken_barh`, such as ``facecolors``,
            ``color``, ``edgecolor``, ``alpha``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.4)
        >>> ax.broken_barh([(0.0, 4.0), (6.5, 3.5)], (0.5, 0.7), facecolors="#0f766e", label="Run")
        >>> ax.broken_barh([(4.0, 2.5), (10.0, 2.0)], (0.5, 0.7), facecolors="#d97706", label="Idle")
        >>> ax.format(xlabel="Wall time ($t$, min)", yticks=[0.85], yticklabels=["GPU-0"])
        >>> ax.legend(loc="ur")
        >>> fig.save("ax_broken_barh_gpu.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.broken_barh(self, xranges, yrange, **kwargs)

    def fill(self, *args: Any, **kwargs: Any) -> Axes:
        r"""Plot one or more filled polygons from positional vertex sequences.

        Accepts Matplotlib-style ``(x, y[, color], ...)`` groups (or ternary
        ``(t, l, r[, color])`` coordinates when drawn on ternary axes) and
        delegates rendering to :func:`plotato.extra_plots.fill`.

        Parameters
        ----------
        *args : Any
            Repeating positional vertex groups ``(x, y)`` or ``(x, y, color)``
            (or ``(t, l, r)`` on ternary axes) specifying polygon vertices as
            1D arrays of equal length (>= 3).
        **kwargs : Any
            Polygon styling keyword arguments forwarded to
            :func:`plotato.extra_plots.fill`, such as ``color``, ``edgecolor``,
            ``linewidth``, ``alpha``, ``hatch``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> theta = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
        >>> ax.fill(np.cos(theta), np.sin(theta), "#0f766e", alpha=0.5, edgecolor="#0f172a")
        >>> ax.format(xlabel="Position ($x$)", ylabel="Position ($y$)", aspect="equal")
        >>> fig.save("ax_fill_hexagon.svg")
        """
        from . import extra_plots as _extra_plots

        if self._is_ternary and len(args) >= 3 and not isinstance(args[2], str):
            tx, ty = self._project_ternary(args[0], args[1], args[2])
            args = (tx, ty, *args[3:])
        return _extra_plots.fill(self, *args, **kwargs)
