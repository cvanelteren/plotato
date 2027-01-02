"""2D array multi-column line emission helper for Plotato Axes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from collections.abc import Sequence
from ._typing import ArrayLike, GuidePlacement
import numpy as np
from ._axes_helpers import (
    _ArtistHandle,
    _ArtistList,
    _normalize_linestyle_and_dashes,
    _to_float_array,
)
from .data import (
    to_numeric_or_categorical,
)

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes1DEmit2DMixin(_MixinBase):
    """2D array multi-column line emission helper for Plotato Axes."""

    def _plot_emit_2d_y(
        self,
        *,
        x: ArrayLike,
        y: ArrayLike,
        y_2d: np.ndarray,
        raw_x_temporal: object,
        autoformat: bool,
        has_stat_reduction: bool,
        eff_means: bool,
        eff_medians: bool,
        barstds: bool | float | Sequence[float],
        boxstds: bool | float | Sequence[float],
        shadestds: bool | float | Sequence[float],
        fadestds: bool | float | Sequence[float],
        barpctiles: bool | float | Sequence[float],
        boxpctiles: bool | float | Sequence[float],
        shadepctiles: bool | float | Sequence[float],
        fadepctiles: bool | float | Sequence[float],
        style: dict[str, Any],
        dashes: Any,
        eff_label: Any,
        markevery: object = None,
        alpha: float,
        zorder: int | None,
        negpos: bool,
        negcolor: str | None,
        poscolor: str | None,
        colorbar: GuidePlacement,
        colorbar_kw: dict[str, object] | None,
        legend: GuidePlacement,
        legend_kw: dict[str, object] | None,
    ) -> _ArtistList:
        """Emit 2D ``y`` input via statistical reduction or column-by-column line iteration."""
        x_2d: np.ndarray | None = None
        if x is None:
            x_num = np.arange(y_2d.shape[0], dtype=np.float64)
            x_cats, x_dt = None, False
        else:
            x_probe = np.asarray(x)
            if x_probe.ndim == 2:
                x_2d = _to_float_array(x)
                x_num = x_2d[:, 0]
                x_cats, x_dt = None, False
            else:
                x_num, x_cats, x_dt = to_numeric_or_categorical(x)
                if autoformat and x_cats is None and not x_dt:
                    self._maybe_auto_reverse(x_arr=x_num)
        self._apply_auto_axis_types(x_cats, None, x_dt, False)
        if raw_x_temporal is not None and x_2d is None:
            self._apply_temporal_x_ticks(raw_x_temporal, x_num, x_dt)

        created_handles: list[_ArtistHandle] = []
        cycle_prop = style["cycle_prop"]
        if has_stat_reduction:
            use_col = (
                style["resolved_color"]
                if style["resolved_color"] is not None
                else (
                    style["call_colors"][0]
                    if style["call_colors"]
                    else self._handle.next_cycle_color(self._id)
                )
            )
            center = self._draw_2d_stat_reduction(
                x_num,
                y_2d,
                means=eff_means,
                medians=eff_medians,
                barstds=barstds,
                boxstds=boxstds,
                shadestds=shadestds,
                fadestds=fadestds,
                barpctiles=barpctiles,
                boxpctiles=boxpctiles,
                shadepctiles=shadepctiles,
                fadepctiles=fadepctiles,
                color=use_col,
                alpha=float(alpha),
                zorder=zorder,
            )
            lbl_str = (
                eff_label
                if isinstance(eff_label, str) or eff_label is None
                else str(eff_label)
            )
            s_idx = self._handle.add_line(
                self._id,
                x_num,
                center,
                label=lbl_str,
                color=use_col,
                linewidth=style["resolved_lw"],
                linestyle=style["resolved_ls_str"],
                marker=style["resolved_mk"],
                markersize=style["resolved_ms"],
                markerfacecolor=style["resolved_mfc"],
                markeredgecolor=style["resolved_mec"],
                markeredgewidth=style["resolved_mew"],
                dash_pattern=style["resolved_dash_pattern"],
                dash_offset=style["resolved_dash_offset"],
                capstyle=style["resolved_capstyle"],
                alpha=float(alpha),
                step=style["resolved_step"],
                zorder=zorder,
            )
            created_handles.append(
                _ArtistHandle(
                    self,
                    kind="line",
                    label=lbl_str,
                    color=use_col,
                    linewidth=style["resolved_lw"],
                    linestyle=style["resolved_ls_str"],
                    marker=style["resolved_mk"],
                    markersize=style["resolved_ms"],
                    markerfacecolor=style["resolved_mfc"],
                    markeredgecolor=style["resolved_mec"],
                    markeredgewidth=style["resolved_mew"],
                    drawstyle=style["resolved_step"],
                    alpha=float(alpha),
                    series_idx=s_idx,
                )
            )
        else:
            if x_2d is not None:
                mat = y_2d if y_2d.shape[0] == x_2d.shape[0] else y_2d.T
                ncols = min(x_2d.shape[1], mat.shape[1])
            else:
                mat = (
                    y_2d
                    if y_2d.shape[0] == x_num.size
                    else (y_2d.T if y_2d.shape[1] == x_num.size else y_2d)
                )
                ncols = mat.shape[1]
            if isinstance(eff_label, (list, tuple)):
                lbls = list(eff_label)
            elif eff_label is None and hasattr(y, "columns"):
                lbls = [str(col_n) for col_n in getattr(y, "columns")]
            else:
                lbls = [eff_label if i == 0 else None for i in range(ncols)]
            for col_idx in range(ncols):
                col_color = cycle_prop(col_idx, "color", style["resolved_color"])
                col_ls_raw = cycle_prop(col_idx, "linestyle", style["resolved_ls"])
                col_ls, col_dp, col_do = _normalize_linestyle_and_dashes(
                    col_ls_raw, dashes=dashes
                )
                col_lw = cycle_prop(col_idx, "linewidth", style["resolved_lw"])
                col_mk = cycle_prop(col_idx, "marker", style["resolved_mk"])
                col_ms = cycle_prop(col_idx, "markersize", style["resolved_ms"])
                col_alpha = float(cycle_prop(col_idx, "alpha", None) or alpha)
                col_lbl = lbls[col_idx] if col_idx < len(lbls) else None
                col_lbl_str = str(col_lbl) if col_lbl is not None else None
                col_x = x_2d[:, col_idx] if x_2d is not None else x_num
                s_idx = self._current_series_count()
                self._emit_line_or_negpos(
                    col_x,
                    mat[:, col_idx],
                    label=col_lbl_str,
                    color=col_color,
                    linewidth=col_lw,
                    linestyle=col_ls,
                    marker=col_mk,
                    markersize=col_ms,
                    markerfacecolor=style["resolved_mfc"],
                    markeredgecolor=style["resolved_mec"],
                    markeredgewidth=style["resolved_mew"],
                    markevery=markevery,
                    dash_pattern=col_dp,
                    dash_offset=col_do,
                    capstyle=style["resolved_capstyle"],
                    alpha=col_alpha,
                    step=style["resolved_step"],
                    zorder=zorder,
                    negpos=bool(negpos),
                    negcolor=negcolor,
                    poscolor=poscolor,
                )
                created_handles.append(
                    _ArtistHandle(
                        self,
                        kind="line",
                        label=col_lbl_str,
                        color=col_color,
                        linewidth=col_lw,
                        linestyle=col_ls,
                        marker=col_mk,
                        markersize=col_ms,
                        markerfacecolor=style["resolved_mfc"],
                        markeredgecolor=style["resolved_mec"],
                        markeredgewidth=style["resolved_mew"],
                        drawstyle=style["resolved_step"],
                        alpha=col_alpha,
                        series_idx=s_idx,
                    )
                )
        self.lines.extend(created_handles)
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return _ArtistList(self, created_handles)
