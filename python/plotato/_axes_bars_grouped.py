"""Grouped hue/stacked and 2D matrix bar rendering helpers for Plotato Axes."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, cast
from ._typing import ArrayLike, GuidePlacement, NumericScalar
from ._typing import DataContainer, LabelLike
import numpy as np
from ._axes_helpers import (
    _ArtistHandle,
    _ArtistList,
)
from .data import (
    compute_dodged_offsets,
    encode_categories_with_order,
    extract_xy,
    is_categorical_array,
    to_numeric_or_categorical,
)

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


def _fill_between_fast_1d_numpy(
    self: Axes | _MixinBase,
    x: np.ndarray,
    y1: np.ndarray,
    y2: object,
    raw_color: object,
    alpha: float | None,
    edgecolor: str | None,
    raw_ew: float | None,
    raw_label: LabelLike | Sequence[str] | None,
    zorder: int | float | None,
    hatch: str | None,
) -> Axes | None:
    """Fast path for finite 1D numeric NumPy ``ax.fill_between(x, y1, y2)``."""
    if (
        x.ndim != 1
        or y1.ndim != 1
        or x.dtype.kind not in "fiu"
        or y1.dtype.kind not in "fiu"
        or (raw_color is not None and type(raw_color) is not str)
        or (y1.size == 1 and x.size != 1)
    ):
        return None
    if isinstance(y2, (int, float)) and type(y2) in (int, float):
        y2_ok = math.isfinite(y2)
    elif (
        isinstance(y2, np.ndarray)
        and type(y2) is np.ndarray
        and y2.ndim == 1
        and y2.dtype.kind in "fiu"
    ):
        y2_ok = bool(np.isfinite(y2).all())
    else:
        return None
    if not (y2_ok and bool(np.isfinite(x).all()) and bool(np.isfinite(y1).all())):
        return None
    f_col: str | None = raw_color if isinstance(raw_color, str) else None
    f_alpha = 0.35 if alpha is None else float(alpha)
    f_ew = float(raw_ew) if raw_ew is not None else None
    f_lbl = str(raw_label) if raw_label is not None else None
    if x.size > 0:
        self._handle.add_fill_between(
            self._id,
            x,
            y1,
            y2=y2,
            color=f_col,
            alpha=f_alpha,
            edgecolor=edgecolor,
            edgewidth=f_ew,
            label=f_lbl,
            zorder=int(zorder) if zorder is not None else None,
            hatch=hatch,
        )
    fb_handle = _ArtistHandle(
        self,
        kind="patch",
        label=f_lbl,
        color=f_col,
        edgecolor=edgecolor,
        linewidth=f_ew,
        alpha=f_alpha,
        hatch=hatch,
    )
    self.collections.append(fb_handle)
    return cast("Axes", fb_handle)


class _AxesBarsGroupedMixin(_MixinBase):
    """Grouped hue/stacked and 2D matrix bar rendering helpers for Plotato Axes."""

    def _bar_impl_grouped_hue(
        self,
        *,
        groups: list[tuple[object, dict[str, object]]],
        data: DataContainer,
        pos_arg: object,
        val_arg: object,
        bottom: NumericScalar | ArrayLike,
        horizontal: bool,
        stacked: bool,
        scalar_width: float,
        scalar_alpha: float,
        scalar_color: str | None,
        scalar_ec: str | None,
        scalar_hatch: str | None,
        edgewidth: float | None,
        label: LabelLike,
        zorder: int | None,
        call_colors: list[str] | None,
        eff_bar_width: Callable[[float, np.ndarray], float],
    ) -> _ArtistList:
        bar_handles: list[_ArtistHandle] = []
        _eff_bar_width = eff_bar_width
        raw_pos, _ = extract_xy(data=data, x=pos_arg, y=val_arg)
        if raw_pos is None:
            raise ValueError("bar() requires position coordinates when using hue/by")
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
                else (label if isinstance(label, str) or label is None else str(label))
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

    def _bar_impl_2d_matrix(
        self,
        *,
        val_raw: np.ndarray,
        pos_arg: object,
        df_index_cats: list[str] | None,
        tick_label: list[str] | None,
        bottom: NumericScalar | ArrayLike,
        horizontal: bool,
        stacked: bool,
        scalar_width: float,
        scalar_alpha: float,
        scalar_color: str | None,
        scalar_ec: str | None,
        scalar_hatch: str | None,
        edgewidth: float | None,
        label: LabelLike,
        zorder: int | None,
        call_colors: list[str] | None,
        eff_bar_width: Callable[[float, np.ndarray], float],
    ) -> _ArtistList:
        bar_handles: list[_ArtistHandle] = []
        _eff_bar_width = eff_bar_width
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
        eff_w_2d = _eff_bar_width(scalar_width, np.asarray(pos_num, dtype=np.float64))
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
                    else (call_colors[j % len(call_colors)] if call_colors else None)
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
                    else (call_colors[j % len(call_colors)] if call_colors else None)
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
