"""Line emission, autoformat labels, and rasterized plot helpers for Plotato Axes."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ._typing import (
    ColorLike,
    ColormapLike,
    ColorSequence,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LabelLike,
    LineStyleLike,
    MarkerLike,
    NormLike,
    StepWhere,
)
import numpy as np
from ._axes_helpers import (
    Mappable,
    _ArtistHandle,
    _ArtistList,
    _coerce_single_color,
    _normalize_linestyle_and_dashes,
    _to_float_array,
)
from .rc import rc
from .data import (
    extract_1d_values,
    extract_grouped_hue,
    extract_xy,
    finite_runs,
    split_negpos_runs,
)

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


def _plot_fast_1d_numpy(
    self: _MixinBase,
    fx: np.ndarray,
    fy: np.ndarray,
    *,
    autoformat_eff: bool,
    eff_label: object,
    color: ColorLike | ColorSequence | None,
    c: ColorLike | ColorSequence | None,
    linewidth: float | None,
    lw: float | None,
    linestyle: LineStyleLike | None,
    ls: LineStyleLike | None,
    dashes: Sequence[float] | None,
    solid_capstyle: str | None,
    dash_capstyle: str | None,
    marker: MarkerLike | None,
    markersize: float | None,
    ms: float | None,
    mec: ColorLike | None,
    markeredgecolor: ColorLike | None,
    mfc: ColorLike | None,
    markerfacecolor: ColorLike | None,
    mew: float | None,
    markeredgewidth: float | None,
    markevery: object = None,
    alpha: float,
    step: StepWhere | str | None,
    drawstyle: str | None,
    zorder: int | None,
    colorbar: GuidePlacement | None,
    colorbar_kw: dict[str, object] | None,
    legend: GuidePlacement | None,
    legend_kw: dict[str, object] | None,
) -> _ArtistList:
    """Fast path for plain 1D numeric NumPy ``ax.plot(x, y, ...)``."""
    if autoformat_eff:
        self._maybe_auto_reverse(x_arr=fx)
    f_col_raw = color if color is not None else c
    f_color = (
        f_col_raw
        if (f_col_raw is None or type(f_col_raw) is str)
        else _coerce_single_color(f_col_raw)
    )
    f_lw = (
        linewidth
        if linewidth is not None
        else (
            lw
            if lw is not None
            else (float(rc["linewidth"]) if rc.is_explicit("linewidth") else None)
        )
    )
    f_ls_raw = linestyle if linestyle is not None else ls
    if dashes is None and (f_ls_raw is None or type(f_ls_raw) is str):
        f_ls = f_ls_raw
        f_dp = None
        f_do = None
    else:
        f_ls, f_dp, f_do = _normalize_linestyle_and_dashes(f_ls_raw, dashes=dashes)
    f_cap = None
    if dash_capstyle is not None or solid_capstyle is not None:
        if f_dp is not None or (
            f_ls is not None and f_ls not in ("-", "solid", "none", "None", "")
        ):
            f_cap = (
                str(dash_capstyle) if dash_capstyle is not None else str(solid_capstyle)
            )
        elif solid_capstyle is not None:
            f_cap = str(solid_capstyle)
        else:
            f_cap = str(dash_capstyle)
    f_ms = markersize if markersize is not None else ms
    f_mfc_raw = mfc if mfc is not None else markerfacecolor
    f_mfc = (
        f_mfc_raw
        if (f_mfc_raw is None or type(f_mfc_raw) is str)
        else _coerce_single_color(f_mfc_raw)
    )
    f_mec_raw = mec if mec is not None else markeredgecolor
    f_mec = (
        f_mec_raw
        if (f_mec_raw is None or type(f_mec_raw) is str)
        else _coerce_single_color(f_mec_raw)
    )
    f_mew = mew if mew is not None else markeredgewidth
    f_step = step
    if f_step is None and drawstyle is not None:
        ds_low = str(drawstyle).strip().lower()
        if ds_low.startswith("steps-"):
            f_step = ds_low.split("-", 1)[1]
        elif ds_low == "steps":
            f_step = "pre"
    f_lbl = (
        eff_label
        if (eff_label is None or isinstance(eff_label, str))
        else str(eff_label)
    )
    s_idx = self._emit_line_or_negpos(
        fx,
        fy,
        label=f_lbl,
        color=f_color,
        linewidth=f_lw,
        linestyle=f_ls,
        marker=marker if marker is None or isinstance(marker, str) else str(marker),
        markersize=f_ms,
        markerfacecolor=f_mfc,
        markeredgecolor=f_mec,
        markeredgewidth=f_mew,
        markevery=markevery,
        dash_pattern=f_dp,
        dash_offset=f_do,
        capstyle=f_cap,
        alpha=float(alpha),
        step=f_step,
        zorder=zorder,
        negpos=False,
        negcolor=None,
        poscolor=None,
    )
    h_line = _ArtistHandle(
        self,
        kind="line",
        label=f_lbl,
        color=f_color,
        linewidth=f_lw,
        linestyle=f_ls,
        marker=marker,
        markersize=f_ms,
        markerfacecolor=f_mfc,
        markeredgecolor=f_mec,
        markeredgewidth=f_mew,
        drawstyle=f_step,
        alpha=float(alpha),
        series_idx=s_idx,
    )
    self.lines.append(h_line)
    if colorbar is not None or legend is not None:
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
    return _ArtistList(self, [h_line])


class _Axes1DEmitMixin(_MixinBase):
    """Line emission, autoformat labels, and rasterized plot helpers for Plotato Axes."""

    def _emit_line_or_negpos(
        self,
        x_num: np.ndarray,
        y_num: np.ndarray,
        *,
        label: str | None,
        color: str | None,
        linewidth: float | None,
        linestyle: str | None,
        marker: str | None,
        markersize: float | None,
        markerfacecolor: str | None = None,
        markeredgecolor: str | None = None,
        markeredgewidth: float | None = None,
        markevery: object = None,
        dash_pattern: list[float] | None = None,
        dash_offset: float | None = None,
        capstyle: str | None = None,
        alpha: float,
        step: str | None,
        zorder: int | None,
        negpos: bool,
        negcolor: str | None,
        poscolor: str | None,
    ) -> int:
        if (
            markevery is not None
            and marker is not None
            and str(marker).strip().lower() not in ("", "none")
        ):
            from ._axes_1d_parse import _emit_line_with_markevery

            return _emit_line_with_markevery(
                self,
                x_num,
                y_num,
                markevery=markevery,
                marker=marker,
                label=label,
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                markersize=markersize,
                markerfacecolor=markerfacecolor,
                markeredgecolor=markeredgecolor,
                markeredgewidth=markeredgewidth,
                dash_pattern=dash_pattern,
                dash_offset=dash_offset,
                capstyle=capstyle,
                alpha=alpha,
                step=step,
                zorder=zorder,
                negpos=negpos,
                negcolor=negcolor,
                poscolor=poscolor,
            )
        if not negpos:
            x_arr = (
                x_num
                if type(x_num) is np.ndarray
                and x_num.ndim == 1
                and x_num.dtype == np.float64
                else _to_float_array(x_num).ravel()
            )
            y_arr = (
                y_num
                if type(y_num) is np.ndarray
                and y_num.ndim == 1
                and y_num.dtype == np.float64
                else _to_float_array(y_num).ravel()
            )
            add_split = getattr(self._handle, "add_line_split", None)
            if add_split is not None:
                return int(
                    add_split(
                        self._id,
                        x_arr,
                        y_arr,
                        label=label,
                        color=color,
                        linewidth=linewidth,
                        linestyle=linestyle,
                        marker=marker,
                        markersize=markersize,
                        markerfacecolor=markerfacecolor,
                        markeredgecolor=markeredgecolor,
                        markeredgewidth=markeredgewidth,
                        dash_pattern=dash_pattern,
                        dash_offset=dash_offset,
                        capstyle=capstyle,
                        alpha=alpha,
                        step=step,
                        zorder=zorder,
                    )
                )
            valid = np.isfinite(x_arr) & np.isfinite(y_arr)
            if x_arr.size > 0 and not np.all(valid):
                runs = finite_runs(valid)
                if not runs:
                    return int(
                        self._handle.add_line(
                            self._id,
                            np.empty(0, dtype=np.float64),
                            np.empty(0, dtype=np.float64),
                            label=label,
                            color=color,
                            linewidth=linewidth,
                            linestyle=linestyle,
                            marker=marker,
                            markersize=markersize,
                            markerfacecolor=markerfacecolor,
                            markeredgecolor=markeredgecolor,
                            markeredgewidth=markeredgewidth,
                            dash_pattern=dash_pattern,
                            dash_offset=dash_offset,
                            capstyle=capstyle,
                            alpha=alpha,
                            step=step,
                            zorder=zorder,
                        )
                    )
                seg_color = (
                    color
                    if color is not None
                    else self._handle.next_cycle_color(self._id)
                )
                first_idx = 0
                for idx_r, (s_idx, e_idx) in enumerate(runs):
                    res_idx = int(
                        self._handle.add_line(
                            self._id,
                            x_arr[s_idx:e_idx],
                            y_arr[s_idx:e_idx],
                            label=label if idx_r == 0 else None,
                            color=seg_color,
                            linewidth=linewidth,
                            linestyle=linestyle,
                            marker=marker,
                            markersize=markersize,
                            markerfacecolor=markerfacecolor,
                            markeredgecolor=markeredgecolor,
                            markeredgewidth=markeredgewidth,
                            dash_pattern=dash_pattern,
                            dash_offset=dash_offset,
                            capstyle=capstyle,
                            alpha=alpha,
                            step=step,
                            zorder=zorder,
                        )
                    )
                    if idx_r == 0:
                        first_idx = res_idx
                return first_idx
            return int(
                self._handle.add_line(
                    self._id,
                    x_arr,
                    y_arr,
                    label=label,
                    color=color,
                    linewidth=linewidth,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=markersize,
                    markerfacecolor=markerfacecolor,
                    markeredgecolor=markeredgecolor,
                    markeredgewidth=markeredgewidth,
                    dash_pattern=dash_pattern,
                    dash_offset=dash_offset,
                    capstyle=capstyle,
                    alpha=alpha,
                    step=step,
                    zorder=zorder,
                )
            )

        x_arr = _to_float_array(x_num).ravel()
        y_arr = _to_float_array(y_num).ravel()
        valid = np.isfinite(x_arr) & np.isfinite(y_arr)
        first_idx = self._current_series_count()
        pos_col = poscolor if poscolor is not None else "#1f77b4"
        neg_col = negcolor if negcolor is not None else "#d62728"
        labeled = False
        for s_idx, e_idx in finite_runs(valid):
            if e_idx - s_idx == 1:
                seg_col = pos_col if y_arr[s_idx] >= 0.0 else neg_col
                self._handle.add_line(
                    self._id,
                    x_arr[s_idx:e_idx],
                    y_arr[s_idx:e_idx],
                    label=label if not labeled else None,
                    color=seg_col,
                    linewidth=linewidth,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=markersize,
                    markerfacecolor=markerfacecolor,
                    markeredgecolor=markeredgecolor,
                    markeredgewidth=markeredgewidth,
                    dash_pattern=dash_pattern,
                    dash_offset=dash_offset,
                    capstyle=capstyle,
                    alpha=alpha,
                    step=step,
                    zorder=zorder,
                )
                labeled = True
                continue
            pos_segs, neg_segs = split_negpos_runs(
                x_arr[s_idx:e_idx],
                y_arr[s_idx:e_idx],
                np.zeros(e_idx - s_idx, dtype=np.float64),
            )
            for xs, ys, _ in pos_segs:
                self._handle.add_line(
                    self._id,
                    xs,
                    ys,
                    label=label if not labeled else None,
                    color=pos_col,
                    linewidth=linewidth,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=markersize,
                    markerfacecolor=markerfacecolor,
                    markeredgecolor=markeredgecolor,
                    markeredgewidth=markeredgewidth,
                    dash_pattern=dash_pattern,
                    dash_offset=dash_offset,
                    capstyle=capstyle,
                    alpha=alpha,
                    step=step,
                    zorder=zorder,
                )
                labeled = True
            for xs, ys, _ in neg_segs:
                self._handle.add_line(
                    self._id,
                    xs,
                    ys,
                    label=label if not labeled else None,
                    color=neg_col,
                    linewidth=linewidth,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=markersize,
                    markerfacecolor=markerfacecolor,
                    markeredgecolor=markeredgecolor,
                    markeredgewidth=markeredgewidth,
                    dash_pattern=dash_pattern,
                    dash_offset=dash_offset,
                    capstyle=capstyle,
                    alpha=alpha,
                    step=step,
                    zorder=zorder,
                )
                labeled = True
        return first_idx

    def _apply_autoformat_labels(
        self,
        auto_xlabel: str | None,
        auto_ylabel: str | None,
    ) -> None:
        if auto_xlabel is None and auto_ylabel is None:
            return
        cur_xlabel: str | None = None
        cur_ylabel: str | None = None
        if hasattr(self._handle, "axes_labels"):
            try:
                cur_xlabel, cur_ylabel = self._handle.axes_labels(self._id)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("Failed to query axes_labels for autoformat: %s", exc)
        fmt_kw = {}
        if auto_xlabel is not None and not cur_xlabel:
            fmt_kw["xlabel"] = auto_xlabel
        if auto_ylabel is not None and not cur_ylabel:
            fmt_kw["ylabel"] = auto_ylabel
        if fmt_kw:
            self.format(**fmt_kw)

    @staticmethod
    def _pop_rasterize_datashade_kwargs(
        extra_kwargs: dict[str, Any],
        *,
        caller: str,
        has_values: bool,
        cmap: ColormapLike | None = None,
        colormap: ColormapLike | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: NormLike | None = None,
        pop_cmap_and_norm: bool = False,
    ) -> dict[str, object]:
        """Extract and validate shared ``datashade`` options for ``plot/scatter(..., rasterize=True)``."""
        if pop_cmap_and_norm:
            ds_cmap = extra_kwargs.pop("cmap", extra_kwargs.pop("colormap", "viridis"))
            ds_vmin = extra_kwargs.pop("vmin", None)
            ds_vmax = extra_kwargs.pop("vmax", None)
            ds_norm = extra_kwargs.pop("norm", None)
        else:
            ds_cmap = (
                cmap
                if cmap is not None
                else (colormap if colormap is not None else "viridis")
            )
            ds_vmin = vmin
            ds_vmax = vmax
            ds_norm = norm
        ds_kw: dict[str, object] = {
            "agg": extra_kwargs.pop("agg", "mean" if has_values else "count"),
            "how": extra_kwargs.pop("how", None),
            "cmap": ds_cmap,
            "nx": extra_kwargs.pop("nx", None),
            "ny": extra_kwargs.pop("ny", None),
            "bins": extra_kwargs.pop("bins", None),
            "resolution": extra_kwargs.pop("resolution", None),
            "xlim": extra_kwargs.pop("xlim", None),
            "ylim": extra_kwargs.pop("ylim", None),
            "vmin": ds_vmin,
            "vmax": ds_vmax,
            "norm": ds_norm,
            "spread": extra_kwargs.pop("spread", 0),
            "dynspread": extra_kwargs.pop("dynspread", False),
            "min_alpha": float(extra_kwargs.pop("min_alpha", 0.15)),
        }
        if extra_kwargs:
            unknown = ", ".join(sorted(extra_kwargs))
            raise TypeError(
                f"{caller}(..., rasterize=True) got unexpected keyword argument(s): {unknown}"
            )
        return ds_kw

    def _plot_rasterize(
        self,
        args: tuple[object, ...],
        *,
        data: DataContainer,
        x: DataKeyOrArray,
        y: DataKeyOrArray,
        hue: DataKeyOrArray,
        by: DataKeyOrArray,
        label: LabelLike,
        labels: LabelLike,
        alpha: float,
        zorder: int | None,
        colorbar: GuidePlacement,
        colorbar_kw: dict[str, object] | None,
        legend: GuidePlacement,
        legend_kw: dict[str, object] | None,
        extra_kwargs: dict[str, object],
    ) -> Mappable:
        """Delegate ``plot(..., rasterize=True)`` to ``datashade(kind='lines')``."""
        ds_values = extra_kwargs.pop("values", None)
        ds_kw = self._pop_rasterize_datashade_kwargs(
            extra_kwargs,
            caller="plot",
            has_values=ds_values is not None,
            pop_cmap_and_norm=True,
        )

        raw_ds_values = ds_values
        groups_xy: list[tuple[object, object]] = []
        groups_v: list[np.ndarray] | None = None

        if hue is not None or by is not None:
            rx_h, ry_h = x, y
            if len(args) == 1 and ry_h is None:
                ry_h = args[0]
            elif len(args) >= 2:
                if rx_h is None:
                    rx_h = args[0]
                if ry_h is None:
                    ry_h = args[1]
            grouped = extract_grouped_hue(
                data=data,
                x=rx_h,
                y=ry_h,
                hue=hue,
                by=by,
                include_indices=True,
                values=raw_ds_values,
            )
            has_per_group_values = bool(grouped) and all(
                gdict.get("values") is not None for _, gdict in grouped
            )
            v_all_arr: np.ndarray | None = None
            if raw_ds_values is not None and not has_per_group_values:
                ds_values = extract_1d_values(data=data, key_or_values=raw_ds_values)
                v_all_arr = np.asarray(ds_values, dtype=np.float64).ravel()
                has_all_indices = all(
                    gdict.get("indices") is not None for _, gdict in grouped
                )
                if has_all_indices:
                    total_grouped_rows = sum(
                        int(idx_arr.size)
                        for _, gdict in grouped
                        if (idx_arr := gdict.get("indices")) is not None
                    )
                    if v_all_arr.shape[0] != total_grouped_rows:
                        raise ValueError(
                            f"values length ({v_all_arr.shape[0]}) does not match data length ({total_grouped_rows})"
                        )
            if raw_ds_values is not None:
                groups_v = []
            for _gname, gdict in grouped:
                gx_g = gdict.get("x")
                gy_g = gdict.get("y")
                if gy_g is None:
                    continue
                gy_arr = np.asarray(gy_g, dtype=np.float64).ravel()
                gx_arr = (
                    np.arange(gy_arr.shape[0], dtype=np.float64)
                    if gx_g is None
                    else np.asarray(gx_g, dtype=np.float64).ravel()
                )
                groups_xy.append((gx_arr, gy_arr))
                if groups_v is not None:
                    gv_g = gdict.get("values")
                    if gv_g is not None:
                        gv_arr = np.asarray(gv_g, dtype=np.float64).ravel()
                        if gv_arr.shape[0] != gy_arr.shape[0]:
                            raise ValueError(
                                f"values length ({gv_arr.shape[0]}) does not match group length ({gy_arr.shape[0]})"
                            )
                        groups_v.append(gv_arr)
                    elif v_all_arr is not None:
                        idx_arr = gdict.get("indices")
                        if idx_arr is not None and (
                            idx_arr.size == 0
                            or int(np.max(idx_arr)) < v_all_arr.shape[0]
                        ):
                            groups_v.append(v_all_arr[idx_arr])
                        else:
                            groups_v = None
        elif len(args) > 3 and data is None and x is None and y is None:
            if ds_values is not None:
                ds_values = extract_1d_values(data=data, key_or_values=raw_ds_values)
            i = 0
            n_args = len(args)
            while i < n_args:
                if i + 2 < n_args and isinstance(args[i + 2], str):
                    gx_raw, gy_raw = args[i], args[i + 1]
                    i += 3
                elif i + 1 < n_args and isinstance(args[i + 1], str):
                    gy_raw = args[i]
                    gx_raw = None
                    i += 2
                elif i + 1 < n_args:
                    gx_raw, gy_raw = args[i], args[i + 1]
                    i += 2
                else:
                    gy_raw = args[i]
                    gx_raw = None
                    i += 1
                gy_arr = np.asarray(gy_raw, dtype=np.float64)
                if gy_arr.ndim == 2:
                    gx_base = (
                        np.arange(gy_arr.shape[0], dtype=np.float64)
                        if gx_raw is None
                        else np.asarray(gx_raw, dtype=np.float64).ravel()
                    )
                    for col_i in range(gy_arr.shape[1]):
                        groups_xy.append((gx_base, gy_arr[:, col_i].ravel()))
                else:
                    gy_1d = gy_arr.ravel()
                    gx_1d = (
                        np.arange(gy_1d.shape[0], dtype=np.float64)
                        if gx_raw is None
                        else np.asarray(gx_raw, dtype=np.float64).ravel()
                    )
                    groups_xy.append((gx_1d, gy_1d))
        else:
            if ds_values is not None:
                ds_values = extract_1d_values(data=data, key_or_values=raw_ds_values)
            rx, ry = x, y
            if len(args) == 1:
                ry = args[0]
            elif len(args) == 2:
                if (
                    isinstance(args[1], str)
                    and data is None
                    and rx is None
                    and ry is None
                ):
                    ry = args[0]
                else:
                    rx, ry = args[0], args[1]
            elif len(args) >= 3:
                rx, ry = args[0], args[1]
            if data is not None:
                rx, ry = extract_xy(data=data, x=rx, y=ry)
            if ry is None:
                raise ValueError("plot(..., rasterize=True) requires y data")
            ry_probe = ry if isinstance(ry, np.ndarray) else np.asarray(ry)
            if ry_probe.ndim == 2:
                ry_2d = np.asarray(ry_probe, dtype=np.float64)
                gx_base = (
                    np.arange(ry_2d.shape[0], dtype=np.float64)
                    if rx is None
                    else np.asarray(rx, dtype=np.float64).ravel()
                )
                for col_i in range(ry_2d.shape[1]):
                    groups_xy.append((gx_base, ry_2d[:, col_i].ravel()))
            else:
                if rx is None:
                    rx = np.arange(ry_probe.shape[0], dtype=np.float64)
                groups_xy = [(rx, ry)]  # preserve zero-copy single-series ndarray

        if len(groups_xy) == 0:
            rx_final: object = np.empty(0, dtype=np.float64)
            ry_final: object = np.empty(0, dtype=np.float64)
            if ds_values is not None:
                v_empty_chk = np.asarray(ds_values, dtype=np.float64).ravel()
                if v_empty_chk.shape[0] != 0:
                    raise ValueError(
                        f"values length ({v_empty_chk.shape[0]}) does not match data length (0)"
                    )
                rv_final: object = np.empty(0, dtype=np.float64)
            else:
                rv_final = None
        elif len(groups_xy) == 1:
            rx_final, ry_final = groups_xy[0]
            rv_final = groups_v[0] if groups_v is not None else ds_values
        else:
            sep = np.array([np.nan], dtype=np.float64)
            xs_parts: list[np.ndarray] = []
            ys_parts: list[np.ndarray] = []
            group_lens: list[int] = []
            for idx_g, (gx_g, gy_g) in enumerate(groups_xy):
                if idx_g > 0:
                    xs_parts.append(sep)
                    ys_parts.append(sep)
                gx_1 = np.asarray(gx_g, dtype=np.float64).ravel()
                gy_1 = np.asarray(gy_g, dtype=np.float64).ravel()
                xs_parts.append(gx_1)
                ys_parts.append(gy_1)
                group_lens.append(gx_1.shape[0])
            rx_final = np.concatenate(xs_parts)
            ry_final = np.concatenate(ys_parts)
            if ds_values is None:
                rv_final = None
            elif groups_v is not None and len(groups_v) == len(groups_xy):
                vs_parts: list[np.ndarray] = []
                for idx_g, gv_g in enumerate(groups_v):
                    if idx_g > 0:
                        vs_parts.append(sep)
                    vs_parts.append(np.asarray(gv_g, dtype=np.float64).ravel())
                rv_final = np.concatenate(vs_parts)
            else:
                v_flat = np.asarray(ds_values, dtype=np.float64).ravel()
                if v_flat.shape[0] == sum(group_lens):
                    vs_parts = []
                    off = 0
                    for idx_g, gl in enumerate(group_lens):
                        if idx_g > 0:
                            vs_parts.append(sep)
                        vs_parts.append(v_flat[off : off + gl])
                        off += gl
                    rv_final = np.concatenate(vs_parts)
                else:
                    rv_final = v_flat

        eff_lbl = (
            str(labels)
            if labels is not None
            else (str(label) if label is not None else None)
        )
        return self.datashade(
            rx_final,
            ry_final,
            values=rv_final,
            kind="lines",
            alpha=float(alpha),
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
            zorder=zorder,
            label=eff_lbl,
            **ds_kw,
        )
