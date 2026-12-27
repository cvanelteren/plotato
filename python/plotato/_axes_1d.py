"""1D plotting methods (lines, scatter, errorbar, step, stem, spectra) for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from . import data as _mp_data
from . import plot_types as _plot_types
from ._axes_helpers import (
    Mappable,
    _ArtistHandle,
    _ArtistList,
    _coerce_single_color,
    _format_xarray_label,
    _is_duck_pint_quantity,
    _is_duck_xarray_dataarray,
    _normalize_linestyle_and_dashes,
    _parse_mpl_fmt,
    _to_float_array,
)
from ._typing import StepWhere
from .colors import Colormap, parse_color_rgba, rgba_to_hex
from .data import (
    extract_1d_values,
    extract_grouped_hue,
    extract_xy,
    finite_runs,
    split_negpos_runs,
    to_numeric_or_categorical,
)
from .rc import rc
from .wcs import _is_skycoord, _is_wcs_transform, transform_xy_for_wcs

if TYPE_CHECKING:
    from .axes import Axes
    from .streaming import StreamPlot


class _Axes1DMixin:
    """1D plotting methods (lines, scatter, errorbar, step, stem, spectra) for Plotato Axes."""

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
        dash_pattern: list[float] | None = None,
        dash_offset: float | None = None,
        capstyle: str | None = None,
        alpha: float,
        step: str | None,
        zorder: int | None,
        negpos: bool,
        negcolor: str | None,
        poscolor: str | None,
    ) -> None:
        x_arr = _to_float_array(x_num).ravel()
        y_arr = _to_float_array(y_num).ravel()
        valid = np.isfinite(x_arr) & np.isfinite(y_arr)
        if not negpos:
            if x_arr.size > 0 and not np.all(valid):
                runs = finite_runs(valid)
                if not runs:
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
                    return
                seg_color = (
                    color
                    if color is not None
                    else self._handle.next_cycle_color(self._id)
                )
                for idx_r, (s_idx, e_idx) in enumerate(runs):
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
                return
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
            return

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

    def _apply_autoformat_labels(
        self,
        auto_xlabel: str | None,
        auto_ylabel: str | None,
    ) -> None:
        if auto_xlabel is None and auto_ylabel is None:
            return
        cur_xlabel: str | None = None
        cur_ylabel: str | None = None
        try:
            cur_xlabel, cur_ylabel = self._handle.axes_labels(self._id)
        except Exception:
            pass
        fmt_kw: dict[str, Any] = {}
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
        cmap: Any = None,
        colormap: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Any = None,
        pop_cmap_and_norm: bool = False,
    ) -> dict[str, Any]:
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
        ds_kw: dict[str, Any] = {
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
        args: tuple[Any, ...],
        *,
        data: Any,
        x: Any,
        y: Any,
        hue: Any,
        by: Any,
        label: Any,
        labels: Any,
        alpha: float,
        zorder: int | None,
        colorbar: Any,
        colorbar_kw: dict[str, Any] | None,
        legend: Any,
        legend_kw: dict[str, Any] | None,
        extra_kwargs: dict[str, Any],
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
        groups_xy: list[tuple[Any, Any]] = []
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
                        int(gdict["indices"].size)
                        for _, gdict in grouped
                        if gdict.get("indices") is not None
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
            rx_final: Any = np.empty(0, dtype=np.float64)
            ry_final: Any = np.empty(0, dtype=np.float64)
            if ds_values is not None:
                v_empty_chk = np.asarray(ds_values, dtype=np.float64).ravel()
                if v_empty_chk.shape[0] != 0:
                    raise ValueError(
                        f"values length ({v_empty_chk.shape[0]}) does not match data length (0)"
                    )
                rv_final: Any = np.empty(0, dtype=np.float64)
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

    def _plot_parse_inputs(
        self,
        args: tuple[Any, ...],
        *,
        data: Any,
        x: Any,
        y: Any,
        hue: Any,
        by: Any,
        eff_label: Any,
        autoformat: bool,
    ) -> tuple[Any, Any, Any, str | None, Any, Any]:
        """Parse positional args, xarray/pandas containers, pint units, and temporal X."""
        fmt: str | None = None
        if len(args) == 1:
            if (
                data is None
                and (
                    x is not None or y is not None or hue is not None or by is not None
                )
                and (
                    _is_duck_xarray_dataarray(args[0])
                    or hasattr(args[0], "data_vars")
                    or (
                        hasattr(args[0], "columns")
                        and (hasattr(args[0], "iloc") or hasattr(args[0], "get_column"))
                    )
                )
            ):
                data = args[0]
            elif _is_skycoord(args[0]):
                x = args[0]
            else:
                y = args[0]
        elif len(args) == 2:
            if isinstance(args[1], str) and data is None and x is None and y is None:
                if _is_skycoord(args[0]):
                    x, fmt = args[0], args[1]
                else:
                    y, fmt = args[0], args[1]
            else:
                x, y = args[0], args[1]
        elif len(args) == 3:
            x, y, fmt = args[0], args[1], args[2]
        elif len(args) > 3:
            raise TypeError(
                f"plot() expected at most 3 positional arguments, got {len(args)}"
            )

        auto_xlabel: str | None = None
        auto_ylabel: str | None = None
        if data is None and x is None and _is_duck_xarray_dataarray(y):
            da = y
            dims = tuple(getattr(da, "dims", ()))
            coords = getattr(da, "coords", {})
            if dims:
                dim0 = dims[0]
                if dim0 in coords:
                    coord0 = coords[dim0]
                    x = getattr(coord0, "values", coord0)
                    if autoformat:
                        auto_xlabel = _format_xarray_label(coord0, fallback=str(dim0))
                elif autoformat:
                    auto_xlabel = str(dim0)
            if autoformat:
                auto_ylabel = _format_xarray_label(da)
            y = da.values
        else:
            if data is None and _is_duck_xarray_dataarray(x):
                if autoformat:
                    auto_xlabel = _format_xarray_label(x)
                x = x.values
            if data is None and _is_duck_xarray_dataarray(y):
                if autoformat:
                    auto_ylabel = _format_xarray_label(y)
                y = y.values
            elif (
                data is None
                and x is None
                and y is not None
                and hasattr(y, "index")
                and hasattr(y, "columns")
            ):
                idx_obj = getattr(y, "index", None)
                if idx_obj is not None:
                    if autoformat and getattr(idx_obj, "name", None):
                        auto_xlabel = str(idx_obj.name)
                    x = idx_obj
            elif (
                data is None
                and x is None
                and y is not None
                and hasattr(y, "index")
                and hasattr(y, "name")
                and not hasattr(y, "columns")
            ):
                idx_obj = getattr(y, "index", None)
                if idx_obj is not None:
                    if autoformat and getattr(idx_obj, "name", None):
                        auto_xlabel = str(idx_obj.name)
                    x = idx_obj
                s_name = getattr(y, "name", None)
                if s_name is not None:
                    if (
                        autoformat
                        and auto_ylabel is None
                        and not self._format_meta.get("ylabel")
                    ):
                        auto_ylabel = str(s_name)
                    if eff_label is None:
                        eff_label = str(s_name)

        if _is_duck_pint_quantity(x):
            x, pint_x = self._convert_pint_axis(x, "x", autoformat)
            if pint_x is not None:
                if auto_xlabel is None:
                    auto_xlabel = pint_x
                elif "[" not in auto_xlabel:
                    auto_xlabel = f"{auto_xlabel} {pint_x}"
        if _is_duck_pint_quantity(y):
            y, pint_y = self._convert_pint_axis(y, "y", autoformat)
            if pint_y is not None:
                if auto_ylabel is None:
                    auto_ylabel = pint_y
                elif "[" not in auto_ylabel:
                    auto_ylabel = f"{auto_ylabel} {pint_y}"

        # Preserve raw temporal X (cftime / datetime64 / datetime) before numeric conversion.
        raw_x_temporal: Any = None
        if x is not None and not isinstance(x, str):
            raw_x_temporal = x
            x_probe = np.asarray(x)
            if _mp_data.is_cftime_array(x_probe):
                t0 = x_probe.flat[0]
                try:
                    x = np.asarray(
                        [
                            (t - t0).days + (t - t0).seconds / 86400.0
                            for t in x_probe.ravel()
                        ],
                        dtype=np.float64,
                    )
                except Exception:
                    x = np.arange(x_probe.size, dtype=np.float64)

        if autoformat:
            self._apply_autoformat_labels(auto_xlabel, auto_ylabel)

        return data, x, y, fmt, eff_label, raw_x_temporal

    def _plot_resolve_style(
        self,
        *,
        data: Any,
        y: Any,
        hue: Any,
        by: Any,
        eff_means: bool,
        eff_medians: bool,
        fmt: str | None,
        color: str | None,
        c: str | None,
        linewidth: float | None,
        lw: float | None,
        linestyle: Any,
        ls: Any,
        dashes: Any,
        solid_capstyle: str | None,
        dash_capstyle: str | None,
        marker: str | None,
        markersize: float | None,
        ms: float | None,
        mec: str | None,
        markeredgecolor: str | None,
        mfc: str | None,
        markerfacecolor: str | None,
        mew: float | None,
        markeredgewidth: float | None,
        step: str | None,
        drawstyle: str | None,
        cycle: Any,
        cycle_kw: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Resolve line/marker style properties and per-call cycle entries for ``plot()``."""
        fmt_col, fmt_mk, fmt_ls = _parse_mpl_fmt(fmt) if fmt else (None, None, None)
        resolved_color = _coerce_single_color(
            color if color is not None else (c if c is not None else fmt_col)
        )
        n_cyc_hint = 1
        if data is None and hue is None and by is None and y is not None:
            y_pr = np.asarray(y)
            if y_pr.ndim == 2 and not (bool(eff_means or eff_medians)):
                n_cyc_hint = int(y_pr.shape[1])
        cycle_info = self._resolve_call_cycle_entries(
            cycle, cycle_kw, n_items=n_cyc_hint
        )
        call_entries: list[dict[str, Any]] | None = (
            cycle_info[0] if cycle_info is not None else None
        )
        call_offset: int = cycle_info[1] if cycle_info is not None else 0
        call_colors: list[str] | None = (
            [str(e["color"]) for e in call_entries if "color" in e]
            if call_entries is not None
            else None
        ) or None
        resolved_lw = (
            linewidth
            if linewidth is not None
            else (
                lw
                if lw is not None
                else (float(rc["linewidth"]) if rc.is_explicit("linewidth") else None)
            )
        )
        resolved_ls = (
            linestyle if linestyle is not None else (ls if ls is not None else fmt_ls)
        )
        resolved_ls_str, resolved_dash_pattern, resolved_dash_offset = (
            _normalize_linestyle_and_dashes(resolved_ls, dashes=dashes)
        )
        resolved_capstyle: str | None = None
        if resolved_dash_pattern is not None or (
            resolved_ls_str is not None
            and resolved_ls_str not in ("-", "solid", "none", "None", "")
        ):
            resolved_capstyle = (
                str(dash_capstyle)
                if dash_capstyle is not None
                else (str(solid_capstyle) if solid_capstyle is not None else None)
            )
        elif solid_capstyle is not None:
            resolved_capstyle = str(solid_capstyle)
        elif dash_capstyle is not None:
            resolved_capstyle = str(dash_capstyle)

        def _cycle_prop(idx_i: int, key: str, explicit_val: Any) -> Any:
            if explicit_val is not None:
                return explicit_val
            if call_entries is None:
                return None
            ent = call_entries[(call_offset + idx_i) % len(call_entries)]
            return ent.get(key)

        return {
            "resolved_color": resolved_color,
            "call_colors": call_colors,
            "resolved_lw": resolved_lw,
            "resolved_ls": resolved_ls,
            "resolved_ls_str": resolved_ls_str,
            "resolved_dash_pattern": resolved_dash_pattern,
            "resolved_dash_offset": resolved_dash_offset,
            "resolved_capstyle": resolved_capstyle,
            "resolved_mk": marker if marker is not None else fmt_mk,
            "resolved_ms": markersize if markersize is not None else ms,
            "resolved_mfc": _coerce_single_color(
                markerfacecolor if markerfacecolor is not None else mfc
            ),
            "resolved_mec": _coerce_single_color(
                markeredgecolor if markeredgecolor is not None else mec
            ),
            "resolved_mew": (
                float(markeredgewidth)
                if markeredgewidth is not None
                else (float(mew) if mew is not None else None)
            ),
            "resolved_step": step if step is not None else drawstyle,
            "cycle_prop": _cycle_prop,
        }

    def _plot_emit_wcs_or_transformed(
        self,
        *,
        x: Any,
        y: Any,
        transform: Any,
        style: dict[str, Any],
        eff_label: Any,
        alpha: float,
        zorder: int | None,
        colorbar: Any,
        colorbar_kw: dict[str, Any] | None,
        legend: Any,
        legend_kw: dict[str, Any] | None,
    ) -> _ArtistList | None:
        """Emit WCS/SkyCoord or non-data transformed line series when applicable."""
        use_col = (
            style["resolved_color"]
            if style["resolved_color"] is not None
            else (
                style["call_colors"][0]
                if style["call_colors"]
                else self._handle.next_cycle_color(self._id)
            )
        )
        lbl_str = (
            eff_label
            if isinstance(eff_label, str) or eff_label is None
            else str(eff_label)
        )
        if _is_wcs_transform(transform) or _is_skycoord(x):
            tx = transform if transform is not None else (self._wcs_frame or "world")
            gx_pix, gy_pix = transform_xy_for_wcs(self, x, y, tx)
            s_idx = self._handle.add_line(
                self._id,
                gx_pix,
                gy_pix,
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
            handle = _ArtistHandle(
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
            self.lines.append(handle)
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return _ArtistList(self, [handle])

        if transform is not None:
            from .patches import (
                _needs_point_transform,
                _register_transformed_patch_record,
                _transform_points,
            )

            if _needs_point_transform(self, transform):
                x_raw_arr = np.asarray(x, dtype=np.float64).ravel()
                y_raw_arr = (
                    np.asarray(y, dtype=np.float64).ravel()
                    if y is not None
                    else np.arange(x_raw_arr.size, dtype=np.float64)
                )
                n_pt = min(x_raw_arr.size, y_raw_arr.size)
                raw_pts = [
                    (float(x_raw_arr[i]), float(y_raw_arr[i])) for i in range(n_pt)
                ]
                conv_pts = _transform_points(self, raw_pts, transform)
                s_idx = self._handle.add_line(
                    self._id,
                    np.asarray([p[0] for p in conv_pts], dtype=np.float64),
                    np.asarray([p[1] for p in conv_pts], dtype=np.float64),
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
                    exclude_from_bounds=True,
                )
                if s_idx is not None:
                    _register_transformed_patch_record(
                        self,
                        {
                            "owner_handle": self._handle,
                            "layout_key": None,
                            "raw_pts": raw_pts,
                            "transform": transform,
                            "patch_idx": None,
                            "line_idx": s_idx,
                            "closed_line": False,
                        },
                    )
                handle = _ArtistHandle(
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
                self.lines.append(handle)
                self._maybe_add_guides(
                    None,
                    colorbar=colorbar,
                    colorbar_kw=colorbar_kw,
                    legend=legend,
                    legend_kw=legend_kw,
                )
                return _ArtistList(self, [handle])
        return None

    def _plot_emit_2d_y(
        self,
        *,
        x: Any,
        y: Any,
        y_2d: np.ndarray,
        raw_x_temporal: Any,
        autoformat: bool,
        has_stat_reduction: bool,
        eff_means: bool,
        eff_medians: bool,
        barstds: Any,
        boxstds: Any,
        shadestds: Any,
        fadestds: Any,
        barpctiles: Any,
        boxpctiles: Any,
        shadepctiles: Any,
        fadepctiles: Any,
        style: dict[str, Any],
        dashes: Any,
        eff_label: Any,
        alpha: float,
        zorder: int | None,
        negpos: bool,
        negcolor: str | None,
        poscolor: str | None,
        colorbar: Any,
        colorbar_kw: dict[str, Any] | None,
        legend: Any,
        legend_kw: dict[str, Any] | None,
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
                lbls = [str(col_n) for col_n in y.columns]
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

    def plot(
        self,
        *args: Any,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        label: Any = None,
        labels: Any = None,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: Any = None,
        ls: Any = None,
        dashes: Any = None,
        solid_capstyle: str | None = None,
        dash_capstyle: str | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        mec: str | None = None,
        markeredgecolor: str | None = None,
        mfc: str | None = None,
        markerfacecolor: str | None = None,
        mew: float | None = None,
        markeredgewidth: float | None = None,
        alpha: float = 1.0,
        step: str | None = None,
        drawstyle: str | None = None,
        transform: Any = None,
        zorder: int | None = None,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        autoformat: bool | None = None,
        means: bool = False,
        medians: bool = False,
        mean: bool = False,
        median: bool = False,
        barstds: Any = None,
        boxstds: Any = None,
        shadestds: Any = None,
        fadestds: Any = None,
        barpctiles: Any = None,
        boxpctiles: Any = None,
        shadepctiles: Any = None,
        fadepctiles: Any = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        inbounds: bool | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        rasterize: bool = False,
        **extra_kwargs: Any,
    ) -> _ArtistList | Mappable:
        r"""Plot 2D lines and/or markers with cycling, ``data``/``hue`` grouping, and uncertainty bands.

        Supports Matplotlib positional forms ``(y,)``, ``(x, y)``,
        ``(x, y, fmt)``, and repeated groups, as well as DataFrame/xarray
        ``data=`` columns, ``hue=``/``by=`` grouping, UltraPlot column-wise
        summary bands (``mean``/``median`` + ``shadestds``/``barstds``),
        ``negpos`` coloring, and high-speed Rust ``rasterize=True`` datashading.

        Parameters
        ----------
        *args : Any
            Positional coordinate and format groups: ``(y,)``, ``(x, y)``,
            ``(x, y, fmt)``, or repeated ``(x1, y1, fmt1, ...)`` sequences.
        data : DataFrame, Dataset, or mapping of str to array-like, optional
            Tabular or xarray container referenced by ``x``, ``y``, ``hue``,
            and ``by`` keys.
        x : array-like, str, or None, optional
            1D x-coordinates or column name in ``data``.
        y : array-like, 2D array, str, or None, optional
            1D/2D y-coordinates or column name in ``data``.
        hue : str or array-like or None, optional
            Grouping variable splitting observations into multiple color-cycled
            lines.
        by : str or array-like or None, optional
            Alias for ``hue`` specifying the grouping variable.
        label : str or sequence of str or None, optional
            Legend label(s) for single or multi-series line plots.
        labels : sequence of str or None, optional
            Explicit per-series legend labels overriding ``label``.
        color : str or None, optional
            Line and marker stroke color (overridden by ``c`` if omitted).
        c : str or None, optional
            Short alias for ``color``.
        linewidth : float or None, optional
            Line stroke width in points (overridden by ``lw`` if omitted).
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        linestyle : str, tuple, or None, optional
            Line dash style such as ``'-'``, ``'--'``, ``':'``, ``'-.'``,
            ``'none'``, or a custom ``(offset, onoffseq)`` dash tuple.
        ls : str, tuple, or None, optional
            Short alias for ``linestyle`` controlling line dash patterns.
        dashes : sequence of float or None, optional
            Explicit dash on/off ink lengths in points (e.g. ``(4, 2)``).
        solid_capstyle : {'butt', 'round', 'projecting'} or None, optional
            Cap style at the ends of solid line segments.
        dash_capstyle : {'butt', 'round', 'projecting'} or None, optional
            Cap style at the ends of individual dashes.
        marker : str or None, optional
            Marker symbol overlaid at each vertex (e.g. ``'o'``, ``'s'``,
            ``'^'``, ``'x'``).
        markersize : float or None, optional
            Marker diameter in points (overridden by ``ms`` if omitted).
        ms : float or None, optional
            Short alias for ``markersize`` in points.
        mec : str or None, optional
            Short alias for ``markeredgecolor``.
        markeredgecolor : str or None, optional
            Outline stroke color for vertex markers.
        mfc : str or None, optional
            Short alias for ``markerfacecolor``.
        markerfacecolor : str or None, optional
            Fill color for vertex markers.
        mew : float or None, optional
            Short alias for ``markeredgewidth`` in points.
        markeredgewidth : float or None, optional
            Outline stroke width in points for vertex markers.
        alpha : float, default 1.0
            Opacity of lines and markers in ``[0, 1]``.
        step : {'pre', 'post', 'mid'} or None, optional
            Draw piecewise-constant step transitions instead of straight
            segments.
        drawstyle : str or None, optional
            Matplotlib drawstyle string (such as ``'steps-pre'``,
            ``'steps-post'``, ``'steps-mid'``, or ``'default'``).
        transform : Transform or str or None, optional
            Coordinate transform (e.g. ``ax.transAxes`` or geo CRS) applied to
            input coordinates.
        zorder : int or None, optional
            Drawing order relative to other artists.
        negpos : bool, default False
            Color segments above zero with ``poscolor`` and below zero with
            ``negcolor``.
        negcolor : str or None, optional
            Color used for negative values when ``negpos=True``.
        poscolor : str or None, optional
            Color used for non-negative values when ``negpos=True``.
        autoformat : bool or None, optional
            Automatically apply DataFrame/xarray axis labels and metadata when
            available.
        means : bool, default False
            Plot column-wise mean across 2D replicate arrays.
        medians : bool, default False
            Plot column-wise median across 2D replicate arrays.
        mean : bool, default False
            Singular alias for ``means``.
        median : bool, default False
            Singular alias for ``medians``.
        barstds : bool, float, or tuple of (float, float), optional
            Draw standard-deviation error bars around aggregated ``mean``/``median``.
        boxstds : bool, float, or tuple of (float, float), optional
            Draw standard-deviation boxes around aggregated ``mean``/``median``.
        shadestds : bool, float, or tuple of (float, float), optional
            Draw a shaded standard-deviation band around aggregated curves.
        fadestds : bool, float, or tuple of (float, float), optional
            Draw a lighter outer standard-deviation band around aggregated curves.
        barpctiles : bool, float, or tuple of (float, float), optional
            Draw percentile error bars around aggregated ``mean``/``median``.
        boxpctiles : bool, float, or tuple of (float, float), optional
            Draw percentile boxes around aggregated ``mean``/``median``.
        shadepctiles : bool, float, or tuple of (float, float), optional
            Draw a shaded percentile envelope around aggregated curves.
        fadepctiles : bool, float, or tuple of (float, float), optional
            Draw a lighter outer percentile envelope around aggregated curves.
        cycle : str, sequence of str, or Cycle, optional
            Custom property/color cycle applied to multi-series curves.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building ``cycle``.
        inbounds : bool or None, optional
            Restrict automatic y-limits to data visible within explicit x-limits.
        colorbar : bool, str, or None, optional
            Optional colorbar placement directive (e.g. ``'r'``, ``'b'``).
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        rasterize : bool, default False
            When ``True``, delegate to :meth:`datashade` with ``kind="lines"``
            for high-speed pure-Rust raster aggregation of millions of segments.
        **extra_kwargs : Any
            Additional UltraPlot/Matplotlib line styling keyword arguments.

        Returns
        -------
        _ArtistList or Mappable
            List-like handle collection of the plotted line artist(s), or a
            :class:`~plotato.axes.Mappable` when ``rasterize=True``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 8.0, 160)
        >>> y1 = np.exp(-0.25 * t) * np.cos(2.2 * t)
        >>> y2 = np.exp(-0.40 * t) * np.sin(2.2 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.plot(t, y1, color="#0f766e", linewidth=1.8, label="Mode 1")
        >>> ax.plot(t, y2, color="#d97706", linestyle="--", linewidth=1.8, label="Mode 2")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Amplitude ($u$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("plot_damped_modes.svg")
        """
        if zorder is not None and not isinstance(zorder, bool):
            zorder = round(float(zorder))
        if inbounds:
            self._handle.format_axes(self._id, inbounds=True)
        if rasterize:
            return self._plot_rasterize(
                args,
                data=data,
                x=x,
                y=y,
                hue=hue,
                by=by,
                label=label,
                labels=labels,
                alpha=alpha,
                zorder=zorder,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
                extra_kwargs=extra_kwargs,
            )

        autoformat_eff = (
            bool(rc.get("autoformat", True)) if autoformat is None else bool(autoformat)
        )
        eff_label = labels if labels is not None else label
        eff_means = bool(means or mean)
        eff_medians = bool(medians or median)

        # Barycentric (t, l, r) -> Cartesian (x, y) on ternary axes
        if (
            self._is_ternary
            and data is None
            and x is None
            and y is None
            and len(args) >= 3
        ):
            if len(args) == 3 and not isinstance(args[2], str):
                tx, ty = self._project_ternary(args[0], args[1], args[2])
                args = (tx, ty)
            elif len(args) == 4 and isinstance(args[3], str):
                tx, ty = self._project_ternary(args[0], args[1], args[2])
                args = (tx, ty, args[3])

        # Support multi-group positional args: plot(x1, y1, fmt1, x2, y2, fmt2, ...)
        if len(args) > 3 and data is None and x is None and y is None:
            multi_handles: list[_ArtistHandle] = []
            i = 0
            n_args = len(args)
            while i < n_args:
                if i + 2 < n_args and isinstance(args[i + 2], str):
                    grp_args = args[i : i + 3]
                    i += 3
                elif i + 1 < n_args and isinstance(args[i + 1], str):
                    grp_args = args[i : i + 2]
                    i += 2
                elif i + 1 < n_args:
                    grp_args = args[i : i + 2]
                    i += 2
                else:
                    grp_args = args[i : i + 1]
                    i += 1
                sub_res = self.plot(
                    *grp_args,
                    label=eff_label,
                    color=color,
                    c=c,
                    linewidth=linewidth,
                    lw=lw,
                    linestyle=linestyle,
                    ls=ls,
                    dashes=dashes,
                    solid_capstyle=solid_capstyle,
                    dash_capstyle=dash_capstyle,
                    marker=marker,
                    markersize=markersize,
                    ms=ms,
                    mec=mec,
                    markeredgecolor=markeredgecolor,
                    mfc=mfc,
                    markerfacecolor=markerfacecolor,
                    mew=mew,
                    markeredgewidth=markeredgewidth,
                    alpha=alpha,
                    step=step,
                    drawstyle=drawstyle,
                    transform=transform,
                    zorder=zorder,
                    negpos=negpos,
                    negcolor=negcolor,
                    poscolor=poscolor,
                    autoformat=autoformat_eff,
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
                    cycle=cycle,
                    cycle_kw=cycle_kw,
                )
                multi_handles.extend(sub_res)
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return _ArtistList(self, multi_handles)

        data, x, y, fmt, eff_label, raw_x_temporal = self._plot_parse_inputs(
            args,
            data=data,
            x=x,
            y=y,
            hue=hue,
            by=by,
            eff_label=eff_label,
            autoformat=autoformat_eff,
        )

        style = self._plot_resolve_style(
            data=data,
            y=y,
            hue=hue,
            by=by,
            eff_means=eff_means,
            eff_medians=eff_medians,
            fmt=fmt,
            color=color,
            c=c,
            linewidth=linewidth,
            lw=lw,
            linestyle=linestyle,
            ls=ls,
            dashes=dashes,
            solid_capstyle=solid_capstyle,
            dash_capstyle=dash_capstyle,
            marker=marker,
            markersize=markersize,
            ms=ms,
            mec=mec,
            markeredgecolor=markeredgecolor,
            mfc=mfc,
            markerfacecolor=markerfacecolor,
            mew=mew,
            markeredgewidth=markeredgewidth,
            step=step,
            drawstyle=drawstyle,
            cycle=cycle,
            cycle_kw=cycle_kw,
        )

        transformed_res = self._plot_emit_wcs_or_transformed(
            x=x,
            y=y,
            transform=transform,
            style=style,
            eff_label=eff_label,
            alpha=alpha,
            zorder=zorder,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        if transformed_res is not None:
            return transformed_res

        has_stat_reduction = bool(eff_means or eff_medians) or any(
            v is not None and v is not False
            for v in (
                barstds,
                boxstds,
                shadestds,
                fadestds,
                barpctiles,
                boxpctiles,
                shadepctiles,
                fadepctiles,
            )
        )

        # Handle 2D y input directly (no data/hue)
        if data is None and hue is None and by is None and y is not None:
            try:
                y_arr = _to_float_array(y)
            except (TypeError, ValueError):
                y_arr = None
            if y_arr is not None and y_arr.ndim == 2:
                return self._plot_emit_2d_y(
                    x=x,
                    y=y,
                    y_2d=y_arr,
                    raw_x_temporal=raw_x_temporal,
                    autoformat=autoformat_eff,
                    has_stat_reduction=has_stat_reduction,
                    eff_means=eff_means,
                    eff_medians=eff_medians,
                    barstds=barstds,
                    boxstds=boxstds,
                    shadestds=shadestds,
                    fadestds=fadestds,
                    barpctiles=barpctiles,
                    boxpctiles=boxpctiles,
                    shadepctiles=shadepctiles,
                    fadepctiles=fadepctiles,
                    style=style,
                    dashes=dashes,
                    eff_label=eff_label,
                    alpha=alpha,
                    zorder=zorder,
                    negpos=negpos,
                    negcolor=negcolor,
                    poscolor=poscolor,
                    colorbar=colorbar,
                    colorbar_kw=colorbar_kw,
                    legend=legend,
                    legend_kw=legend_kw,
                )

        x_explicit = x is not None
        auto_rev_axis = extra_kwargs.get("_auto_reverse_axis", "x")
        groups = extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        created_handles: list[_ArtistHandle] = []
        cycle_prop = style["cycle_prop"]
        for idx, (hue_label, grp) in enumerate(groups):
            gx = grp["x"]
            gy = grp["y"]
            if gy is None:
                raise ValueError("plot() requires y data")
            if isinstance(gy, np.ma.MaskedArray):
                gy = np.ma.filled(gy, np.nan)
            if isinstance(gx, np.ma.MaskedArray):
                gx = np.ma.filled(gx, np.nan)
            if gx is None:
                gx = np.arange(len(gy), dtype=np.float64)
            x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
            y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
            self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)
            if raw_x_temporal is not None:
                self._apply_temporal_x_ticks(raw_x_temporal, x_num, x_dt)
            elif gx is not None:
                self._apply_temporal_x_ticks(gx, x_num, x_dt)
            if (
                autoformat_eff
                and auto_rev_axis == "x"
                and x_explicit
                and x_cats is None
                and not x_dt
            ):
                self._maybe_auto_reverse(x_arr=x_num)
            elif (
                autoformat_eff and auto_rev_axis == "y" and y_cats is None and not y_dt
            ):
                self._maybe_auto_reverse(y_arr=y_num)

            grp_label = (
                str(hue_label)
                if hue_label is not None
                else (
                    eff_label
                    if isinstance(eff_label, str) or eff_label is None
                    else str(eff_label)
                )
            )
            grp_color = cycle_prop(idx, "color", style["resolved_color"])
            grp_ls_raw = cycle_prop(idx, "linestyle", style["resolved_ls"])
            grp_ls, grp_dp, grp_do = _normalize_linestyle_and_dashes(
                grp_ls_raw, dashes=dashes
            )
            grp_lw = cycle_prop(idx, "linewidth", style["resolved_lw"])
            grp_mk = cycle_prop(idx, "marker", style["resolved_mk"])
            grp_ms = cycle_prop(idx, "markersize", style["resolved_ms"])
            grp_alpha = float(cycle_prop(idx, "alpha", None) or alpha)
            s_idx = self._current_series_count()
            self._emit_line_or_negpos(
                x_num,
                y_num,
                label=grp_label,
                color=grp_color,
                linewidth=grp_lw,
                linestyle=grp_ls,
                marker=grp_mk,
                markersize=grp_ms,
                markerfacecolor=style["resolved_mfc"],
                markeredgecolor=style["resolved_mec"],
                markeredgewidth=style["resolved_mew"],
                dash_pattern=grp_dp,
                dash_offset=grp_do,
                capstyle=style["resolved_capstyle"],
                alpha=grp_alpha,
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
                    label=grp_label,
                    color=grp_color,
                    linewidth=grp_lw,
                    linestyle=grp_ls,
                    marker=grp_mk,
                    markersize=grp_ms,
                    markerfacecolor=style["resolved_mfc"],
                    markeredgecolor=style["resolved_mec"],
                    markeredgewidth=style["resolved_mew"],
                    drawstyle=style["resolved_step"],
                    alpha=grp_alpha,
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

    line = plot

    def linex(self, y: Any, x: Any = None, **kwargs: Any) -> Axes:
        r"""Plot vertical-profile lines with swapped positional order ``(y, x)``.

        Convenience counterpart to :meth:`plot` suited to vertical atmospheric
        or oceanographic profiles where the independent variable is altitude,
        pressure, or depth along the y-axis.

        Parameters
        ----------
        y : array-like
            Vertical coordinate values along the y-axis (or plotted against
            ``x = np.arange(len(y))`` when ``x`` is ``None``).
        x : array-like or None, optional
            Horizontal data values corresponding to each coordinate in ``y``.
        **kwargs : Any
            Line styling and grouping keyword arguments forwarded to
            :meth:`plot` (such as ``color``, ``linewidth``, ``marker``,
            ``label``, ``legend``).

        Returns
        -------
        _ArtistList or Mappable
            Handle collection returned by :meth:`plot`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> depth_m = np.linspace(0.0, 200.0, 60)
        >>> temp_c = 6.0 + 14.0 * np.exp(-depth_m / 65.0)
        >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.6)
        >>> ax.linex(depth_m, temp_c, color="#0f766e", linewidth=2.0, label="CTD Cast")
        >>> ax.format(xlabel="Temperature ($T$, C)", ylabel="Depth ($z$, m)", yreverse=True)
        >>> fig.save("linex_ctd_profile.svg")
        """
        if x is None:
            y_arr = np.asarray(y)
            x_arr = np.arange(len(y_arr), dtype=np.float64)
            return self.plot(x_arr, y, _auto_reverse_axis="y", **kwargs)
        return self.plot(x, y, _auto_reverse_axis="y", **kwargs)

    plotx = linex

    def semilogx(self, *args: Any, base: float = 10.0, **kwargs: Any) -> Axes:
        r"""Plot 2D lines with a logarithmic x-axis scale.

        Calls :meth:`plot` with ``*args`` and ``**kwargs`` and switches the
        x-axis scale to ``'log'`` with base ``base``.

        Parameters
        ----------
        *args : Any
            Positional coordinate and format arguments forwarded to :meth:`plot`.
        base : float, default 10.0
            Logarithm base applied to the x-axis scale.
        **kwargs : Any
            Line styling keyword arguments forwarded to :meth:`plot`.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> freq = np.logspace(0.0, 4.0, 120)
        >>> gain_db = -10.0 * np.log10(1.0 + (freq / 250.0) ** 2)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.semilogx(freq, gain_db, color="#1d4ed8", linewidth=2.0, label="Low-pass")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Gain ($G$, dB)")
        >>> fig.save("semilogx_bode_gain.svg")
        """
        self.plot(*args, **kwargs)
        self.set_xscale("log", base=float(base))
        return self

    def semilogy(self, *args: Any, base: float = 10.0, **kwargs: Any) -> Axes:
        r"""Plot 2D lines with a logarithmic y-axis scale.

        Calls :meth:`plot` with ``*args`` and ``**kwargs`` and switches the
        y-axis scale to ``'log'`` with base ``base``.

        Parameters
        ----------
        *args : Any
            Positional coordinate and format arguments forwarded to :meth:`plot`.
        base : float, default 10.0
            Logarithm base applied to the y-axis scale.
        **kwargs : Any
            Line styling keyword arguments forwarded to :meth:`plot`.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 80)
        >>> activity = 1200.0 * np.exp(-0.48 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.semilogy(t, activity, color="#dc2626", linewidth=2.0, label="Decay")
        >>> ax.format(xlabel="Time ($t$, h)", ylabel="Activity ($A$, Bq)")
        >>> fig.save("semilogy_radioactive_decay.svg")
        """
        self.plot(*args, **kwargs)
        self.set_yscale("log", base=float(base))
        return self

    def loglog(
        self,
        *args: Any,
        basex: float | None = None,
        basey: float | None = None,
        base: float = 10.0,
        **kwargs: Any,
    ) -> Axes:
        r"""Plot 2D lines with logarithmic x- and y-axis scales.

        Calls :meth:`plot` and configures both axes to logarithmic scaling
        using ``basex``/``basey`` (or shared ``base``).

        Parameters
        ----------
        *args : Any
            Positional coordinate and format arguments forwarded to :meth:`plot`.
        basex : float or None, optional
            Logarithm base for the x-axis (defaults to ``base``).
        basey : float or None, optional
            Logarithm base for the y-axis (defaults to ``base``).
        base : float, default 10.0
            Shared logarithm base when ``basex`` or ``basey`` is ``None``.
        **kwargs : Any
            Line styling keyword arguments forwarded to :meth:`plot`.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> k = np.logspace(0.0, 2.5, 90)
        >>> ek = 0.8 * k ** (-5.0 / 3.0)
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.8)
        >>> ax.loglog(k, ek, color="#0f766e", linewidth=2.0, label="Kolmogorov -5/3")
        >>> ax.format(xlabel="Wavenumber ($k$, m$^{-1}$)", ylabel="Energy spectrum ($E(k)$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("loglog_turbulence_spectrum.svg")
        """
        self.plot(*args, **kwargs)
        self.set_xscale("log", base=float(basex if basex is not None else base))
        self.set_yscale("log", base=float(basey if basey is not None else base))
        return self

    def _scatter_rasterize(
        self,
        args: tuple[Any, ...],
        *,
        x: Any,
        y: Any,
        c: Any,
        data: Any,
        color: Any,
        cmap: Any,
        colormap: Any,
        vmin: float | None,
        vmax: float | None,
        norm: Any,
        values: Any,
        alpha: Any,
        label: Any,
        labels: Any,
        zorder: int | None,
        colorbar: Any,
        colorbar_kw: dict[str, Any] | None,
        legend: Any,
        legend_kw: dict[str, Any] | None,
        extra_kwargs: dict[str, Any],
    ) -> Mappable:
        """Delegate ``scatter(..., rasterize=True)`` to ``datashade(kind='points')``."""
        rx, ry, rc_val = x, y, c
        if len(args) >= 1 and rx is None:
            rx = args[0]
        if len(args) >= 2 and ry is None:
            ry = args[1]
        if len(args) >= 4 and rc_val is None:
            rc_val = args[3]
        ds_values: Any = values
        if data is not None:
            rx, ry = extract_xy(data=data, x=rx, y=ry)
            if isinstance(rc_val, str) and rc_val in data:
                rc_val = data[rc_val]
            if isinstance(ds_values, str) and ds_values in data:
                ds_values = data[ds_values]
        if ry is None and rx is not None:
            ry = rx
            rx = np.arange(np.asarray(ry).shape[0], dtype=np.float64)
        if rx is None or ry is None:
            raise ValueError("scatter(..., rasterize=True) requires x and y data")

        n_pts = (
            rx.shape[0]
            if (isinstance(rx, np.ndarray) and rx.ndim == 1)
            else np.asarray(rx).ravel().shape[0]
        )
        ds_categories = extra_kwargs.pop("categories", None)
        ds_color_key = extra_kwargs.pop("color_key", None)

        from_color_kw = rc_val is None and color is not None
        color_source = rc_val if rc_val is not None else color

        if color_source is not None and ds_values is None and ds_categories is None:
            if isinstance(color_source, str):
                parse_color_rgba(color_source)
                ds_categories = np.zeros(n_pts, dtype=np.uint32)
                ds_color_key = [color_source]
            else:
                cs_arr = np.asarray(color_source)
                is_single_rgba = (
                    cs_arr.ndim == 1
                    and cs_arr.shape[0] in (3, 4)
                    and cs_arr.dtype.kind in ("f", "i", "u")
                    and (
                        from_color_kw
                        or (
                            isinstance(color_source, tuple) and n_pts != cs_arr.shape[0]
                        )
                    )
                )
                if is_single_rgba:
                    rgba_t = tuple(float(v) for v in cs_arr.tolist())
                    parse_color_rgba(rgba_t)
                    ds_categories = np.zeros(n_pts, dtype=np.uint32)
                    ds_color_key = [rgba_t]
                elif (
                    cs_arr.ndim == 2
                    and cs_arr.shape[0] == n_pts
                    and cs_arr.shape[1] in (3, 4)
                    and cs_arr.dtype.kind in ("f", "i", "u")
                ):
                    uniq_rgb: list[tuple[float, ...]] = []
                    seen_rgb: dict[tuple[float, ...], int] = {}
                    codes_rgb = np.empty(n_pts, dtype=np.uint32)
                    for idx_c, row in enumerate(cs_arr.tolist()):
                        key_t = tuple(float(v) for v in row)
                        parse_color_rgba(key_t)
                        ci = seen_rgb.get(key_t)
                        if ci is None:
                            ci = len(uniq_rgb)
                            seen_rgb[key_t] = ci
                            uniq_rgb.append(key_t)
                        codes_rgb[idx_c] = ci
                    ds_categories = codes_rgb
                    ds_color_key = uniq_rgb
                elif cs_arr.ndim == 1:
                    if cs_arr.shape[0] != n_pts:
                        raise ValueError(
                            f"scatter(..., rasterize=True) color/c length ({cs_arr.shape[0]}) != x length ({n_pts})"
                        )
                    if cs_arr.dtype.kind in ("f", "i", "u") and not from_color_kw:
                        ds_values = cs_arr
                    else:
                        uniq_order: list[Any] = []
                        seen_map: dict[Any, int] = {}
                        codes_arr = np.empty(n_pts, dtype=np.uint32)
                        for idx_c, item in enumerate(cs_arr.tolist()):
                            ci = seen_map.get(item)
                            if ci is None:
                                ci = len(uniq_order)
                                seen_map[item] = ci
                                uniq_order.append(item)
                            codes_arr[idx_c] = ci
                        all_colors = True
                        for item in uniq_order:
                            try:
                                parse_color_rgba(item)
                            except (ValueError, TypeError):
                                all_colors = False
                                break
                        ds_categories = codes_arr
                        if all_colors:
                            ds_color_key = uniq_order
                else:
                    raise ValueError(
                        f"scatter(..., rasterize=True) expected 1D c/color array or (N, 3|4) RGB(A) array matching x length ({n_pts}), got shape {cs_arr.shape}"
                    )

        ds_kw = self._pop_rasterize_datashade_kwargs(
            extra_kwargs,
            caller="scatter",
            has_values=ds_values is not None,
            cmap=cmap,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            norm=norm,
            pop_cmap_and_norm=False,
        )
        eff_alpha = float(alpha) if isinstance(alpha, (int, float, np.number)) else 1.0
        eff_lbl = (
            str(labels)
            if labels is not None
            else (str(label) if label is not None else None)
        )
        return self.datashade(
            rx,
            ry,
            values=ds_values,
            categories=ds_categories,
            color_key=ds_color_key,
            kind="points",
            alpha=eff_alpha,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
            zorder=zorder,
            label=eff_lbl,
            **ds_kw,
        )

    def _scatter_parse_positional_args(
        self,
        args: tuple[Any, ...],
        *,
        data: Any,
        x: Any,
        y: Any,
        s: Any,
        c: Any,
    ) -> tuple[Any, Any, Any, Any, bool]:
        """Unpack ternary or Cartesian positional scatter arguments and 1-arg ``scatter(y)``."""
        if args:
            if (
                self._is_ternary
                and data is None
                and x is None
                and y is None
                and len(args) >= 3
            ):
                x, y = self._project_ternary(args[0], args[1], args[2])
                if len(args) >= 4 and s is None:
                    s = args[3]
                if len(args) >= 5 and c is None:
                    c = args[4]
                if len(args) > 5:
                    raise TypeError(
                        f"scatter() on ternary axes takes at most 5 positional args (t, l, r, s, c), got {len(args)}"
                    )
            else:
                if len(args) >= 1:
                    if x is not None:
                        raise TypeError(
                            "scatter() got multiple values for argument 'x'"
                        )
                    x = args[0]
                if len(args) >= 2:
                    if y is not None:
                        raise TypeError(
                            "scatter() got multiple values for argument 'y'"
                        )
                    y = args[1]
                if len(args) >= 3:
                    if s is not None:
                        raise TypeError(
                            "scatter() got multiple values for argument 's'"
                        )
                    s = args[2]
                if len(args) >= 4:
                    if c is not None:
                        raise TypeError(
                            "scatter() got multiple values for argument 'c'"
                        )
                    c = args[3]
                if len(args) > 4:
                    raise TypeError(
                        f"scatter() takes at most 4 positional arguments (x, y, s, c), got {len(args)}"
                    )

        auto_x_from_1arg = False
        if y is None and x is not None and data is None and not _is_skycoord(x):
            y = x
            y_probe = np.asarray(y)
            n_pts = (
                y_probe.shape[0] if y_probe.ndim >= 1 else _mp_data._to_numpy_1d(y).size
            )
            x = np.arange(n_pts, dtype=np.float64)
            auto_x_from_1arg = True
        return x, y, s, c, auto_x_from_1arg

    @staticmethod
    def _scatter_resolve_sizes(
        *,
        data: Any,
        s: Any,
        size: Any,
        sizes: Any,
        ms: Any,
        markersize: Any,
        area_size: bool | None,
        absolute_size: bool | None,
        smin: float | None,
        smax: float | None,
        sc_call_entries: list[dict[str, Any]] | None,
    ) -> Any:
        """Resolve scatter marker sizes with UltraPlot ``area_size``/``absolute_size`` scaling."""
        eff_s = s
        for cand_s in (size, sizes, ms, markersize):
            if eff_s is None and cand_s is not None:
                eff_s = cand_s
        if data is not None and isinstance(eff_s, str):
            eff_s = extract_1d_values(data=data, key_or_values=eff_s)
        default_ms = (
            float(rc["lines.markersize"]) if rc.is_explicit("lines.markersize") else 6.0
        )
        if eff_s is not None:
            s_arr_probe = _to_float_array(eff_s)
            eff_area = True if area_size is None else bool(area_size)
            finite_s = s_arr_probe[np.isfinite(s_arr_probe)]
            s_min_d = float(np.min(finite_s)) if finite_s.size > 0 else 0.0
            s_max_d = float(np.max(finite_s)) if finite_s.size > 0 else 0.0
            if absolute_size is not None:
                should_rescale = (
                    (not bool(absolute_size))
                    or (smin is not None)
                    or (smax is not None)
                )
            elif smin is not None or smax is not None:
                should_rescale = True
            elif not eff_area:
                should_rescale = False
            else:
                should_rescale = (
                    (s_arr_probe.size > 1)
                    and (s_max_d <= 1.0 + 1e-12)
                    and (s_min_d >= 0.0)
                )
            if should_rescale and finite_s.size > 0 and s_max_d > s_min_d:
                lo_s = 1.0 if smin is None else float(smin)
                hi_s = (
                    (default_ms**2 if eff_area else default_ms)
                    if smax is None
                    else float(smax)
                )
                s_arr_probe = lo_s + (s_arr_probe - s_min_d) / (s_max_d - s_min_d) * (
                    hi_s - lo_s
                )
            if not eff_area:
                s_arr_probe = np.square(s_arr_probe)
            return s_arr_probe
        if sc_call_entries is None or not any(
            k in sc_call_entries[0] for k in ("sizes", "s", "size", "markersize", "ms")
        ):
            return default_ms**2
        return eff_s

    @staticmethod
    def _scatter_resolve_colors(
        *,
        data: Any,
        c: Any,
        color: Any,
        eff_fc: Any,
    ) -> tuple[Any, Any, list[str] | None]:
        """Resolve scatter ``color``/``facecolor``/``c`` into scalar color, numeric ``c_values``, or string list."""
        c_values = None
        per_point_str_colors: list[str] | None = None
        resolved_color: Any = _coerce_single_color(
            color if color is not None else eff_fc
        )
        if (
            isinstance(resolved_color, (list, tuple))
            and len(resolved_color) > 0
            and isinstance(resolved_color[0], str)
        ):
            if len(resolved_color) > 1:
                per_point_str_colors = [str(v) for v in resolved_color]
            resolved_color = str(resolved_color[0])
        elif (
            isinstance(resolved_color, str) and resolved_color.strip().lower() == "none"
        ):
            resolved_color = "#00000000"

        if c is not None:
            if data is not None and isinstance(c, str):
                c_values = extract_1d_values(data=data, key_or_values=c)
            elif isinstance(c, str):
                resolved_color = c
            else:
                c_probe = np.asarray(c)
                if c_probe.dtype.kind in ("U", "S", "O"):
                    if c_probe.size > 0 and isinstance(c_probe.flat[0], str):
                        if c_probe.size > 1:
                            per_point_str_colors = [str(v) for v in c_probe.ravel()]
                        resolved_color = str(c_probe.flat[0])
                else:
                    c_values = _to_float_array(c_probe)
        return resolved_color, c_values, per_point_str_colors

    def _scatter_emit_wcs_or_transformed(
        self,
        *,
        x: Any,
        y: Any,
        transform: Any,
        c_values: Any,
        scatter_mappable: Any,
        raw_cmap: Any,
        cmap_kw: dict[str, Any] | None,
        norm: Any,
        vmin: float | None,
        vmax: float | None,
        resolved_color: Any,
        call_colors: list[str] | None,
        eff_s: Any,
        marker: str | None,
        resolved_ec: str | None,
        resolved_ew: float | None,
        eff_alpha: float,
        eff_label: Any,
        zorder: int | None,
        colorbar: Any,
        colorbar_kw: dict[str, Any] | None,
        legend: Any,
        legend_kw: dict[str, Any] | None,
    ) -> Mappable | _ArtistHandle | None:
        """Emit WCS/SkyCoord or non-data transformed scatter series when applicable."""
        if _is_wcs_transform(transform) or _is_skycoord(x):
            tx = transform if transform is not None else (self._wcs_frame or "world")
            gx_pix, gy_pix = transform_xy_for_wcs(self, x, y, tx)
            mappable: Mappable | None = None
            if c_values is not None:
                mappable = scatter_mappable(c_values)
                use_cmap: str | None = mappable.colormap
                use_vmin: float | None = mappable.vmin
                use_vmax: float | None = mappable.vmax
            else:
                use_cmap = (
                    self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
                    if (raw_cmap is not None or cmap_kw)
                    else None
                )
                use_vmin, use_vmax = self._apply_norm_and_bounds(norm, vmin, vmax)
            use_col = (
                resolved_color
                if resolved_color is not None
                else (
                    call_colors[0]
                    if call_colors
                    else self._handle.next_cycle_color(self._id)
                )
            )
            lbl_str = (
                eff_label
                if isinstance(eff_label, str) or eff_label is None
                else str(eff_label)
            )
            self._handle.add_scatter(
                self._id,
                gx_pix,
                gy_pix,
                sizes=eff_s,
                color=use_col,
                c_values=c_values,
                colormap=use_cmap,
                vmin=use_vmin,
                vmax=use_vmax,
                marker=marker,
                edgecolor=resolved_ec,
                edgewidth=resolved_ew,
                alpha=eff_alpha,
                label=lbl_str,
                zorder=zorder,
            )
            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return (
                mappable
                if mappable is not None
                else _ArtistHandle(
                    self,
                    kind="marker",
                    label=lbl_str,
                    color=use_col,
                    edgecolor=resolved_ec,
                    sizes=eff_s,
                    alpha=eff_alpha,
                )
            )

        if transform is not None:
            from .patches import (
                _needs_point_transform,
                _next_series_idx,
                _register_transformed_patch_record,
                _transform_points,
            )

            if _needs_point_transform(self, transform):
                x_raw_arr = np.asarray(x, dtype=np.float64).ravel()
                y_raw_arr = (
                    np.asarray(y, dtype=np.float64).ravel()
                    if y is not None
                    else np.arange(x_raw_arr.size, dtype=np.float64)
                )
                n_pt = min(x_raw_arr.size, y_raw_arr.size)
                raw_pts = [
                    (float(x_raw_arr[i]), float(y_raw_arr[i])) for i in range(n_pt)
                ]
                # Validate transform ownership immediately (e.g., cross-figure checks)
                _transform_points(self, raw_pts, transform)
                mappable_tf: Mappable | None = None
                if c_values is not None:
                    mappable_tf = scatter_mappable(c_values)
                    use_cmap_tf: str | None = mappable_tf.colormap
                    use_vmin_tf: float | None = mappable_tf.vmin
                    use_vmax_tf: float | None = mappable_tf.vmax
                else:
                    use_cmap_tf = (
                        self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
                        if (raw_cmap is not None or cmap_kw)
                        else None
                    )
                    use_vmin_tf, use_vmax_tf = self._apply_norm_and_bounds(
                        norm, vmin, vmax
                    )
                use_col_tf = (
                    resolved_color
                    if resolved_color is not None
                    else (
                        call_colors[0]
                        if call_colors
                        else self._handle.next_cycle_color(self._id)
                    )
                )
                lbl_str_tf = (
                    eff_label
                    if isinstance(eff_label, str) or eff_label is None
                    else str(eff_label)
                )
                scatter_idx = _next_series_idx(self)
                nan_arr = np.full(n_pt, np.nan, dtype=np.float64)
                self._handle.add_scatter(
                    self._id,
                    nan_arr,
                    nan_arr,
                    sizes=eff_s,
                    color=use_col_tf,
                    c_values=c_values,
                    colormap=use_cmap_tf,
                    vmin=use_vmin_tf,
                    vmax=use_vmax_tf,
                    marker=marker,
                    edgecolor=resolved_ec,
                    edgewidth=resolved_ew,
                    alpha=eff_alpha,
                    label=lbl_str_tf,
                    zorder=zorder,
                )
                if scatter_idx is not None:
                    _register_transformed_patch_record(
                        self,
                        {
                            "owner_handle": self._handle,
                            "layout_key": None,
                            "raw_pts": raw_pts,
                            "transform": transform,
                            "patch_idx": None,
                            "line_idx": None,
                            "scatter_idx": scatter_idx,
                            "closed_line": False,
                        },
                    )
                self._maybe_add_guides(
                    mappable_tf,
                    colorbar=colorbar,
                    colorbar_kw=colorbar_kw,
                    legend=legend,
                    legend_kw=legend_kw,
                )
                return (
                    mappable_tf
                    if mappable_tf is not None
                    else _ArtistHandle(
                        self,
                        kind="marker",
                        label=lbl_str_tf,
                        color=use_col_tf,
                        edgecolor=resolved_ec,
                        sizes=eff_s,
                        alpha=eff_alpha,
                    )
                )
        return None

    def _scatter_emit_2d_y(
        self,
        *,
        x: Any,
        y_2d: np.ndarray,
        auto_x_from_1arg: bool,
        has_stat_reduction: bool,
        eff_means: bool,
        eff_medians: bool,
        eff_barstds: Any,
        eff_boxstds: Any,
        eff_shadestds: Any,
        eff_fadestds: Any,
        eff_barpctiles: Any,
        eff_boxpctiles: Any,
        eff_shadepctiles: Any,
        eff_fadepctiles: Any,
        eff_s: Any,
        c_values: Any,
        scatter_mappable: Any,
        sc_cycle_prop: Any,
        resolved_color: Any,
        call_colors: list[str] | None,
        raw_cmap: Any,
        cmap_kw: dict[str, Any] | None,
        norm: Any,
        vmin: float | None,
        vmax: float | None,
        marker: str | None,
        resolved_ec: str | None,
        resolved_ew: float | None,
        eff_alpha: float,
        eff_label: Any,
        zorder: int | None,
        colorbar: Any,
        colorbar_kw: dict[str, Any] | None,
        legend: Any,
        legend_kw: dict[str, Any] | None,
    ) -> Mappable | _ArtistHandle:
        """Emit 2D ``y`` scatter via statistical reduction or column iteration."""
        x_probe = np.asarray(x) if x is not None else None
        if has_stat_reduction:
            if auto_x_from_1arg:
                x_num = np.arange(y_2d.shape[1], dtype=np.float64)
                x_cats, x_dt = None, False
            elif x_probe is None or x_probe.ndim != 1 or x_probe.size != y_2d.shape[1]:
                x_num = np.arange(y_2d.shape[0], dtype=np.float64)
                x_cats, x_dt = None, False
            else:
                x_num, x_cats, x_dt = to_numeric_or_categorical(x)
            self._apply_auto_axis_types(x_cats, None, x_dt, False)
            if x is not None and (x_probe is None or x_probe.ndim != 2):
                self._apply_temporal_x_ticks(x, x_num, x_dt)
            use_col = (
                resolved_color
                if resolved_color is not None
                else (
                    call_colors[0]
                    if call_colors
                    else self._handle.next_cycle_color(self._id)
                )
            )
            center = self._draw_2d_stat_reduction(
                x_num,
                y_2d,
                means=eff_means,
                medians=eff_medians,
                barstds=eff_barstds,
                boxstds=eff_boxstds,
                shadestds=eff_shadestds,
                fadestds=eff_fadestds,
                barpctiles=eff_barpctiles,
                boxpctiles=eff_boxpctiles,
                shadepctiles=eff_shadepctiles,
                fadepctiles=eff_fadepctiles,
                color=use_col,
                alpha=eff_alpha,
                zorder=zorder,
            )
            lbl_str = (
                eff_label
                if isinstance(eff_label, str) or eff_label is None
                else str(eff_label)
            )
            self._handle.add_scatter(
                self._id,
                x_num,
                center,
                sizes=eff_s,
                color=use_col,
                c_values=None,
                colormap=None,
                vmin=None,
                vmax=None,
                marker=marker,
                edgecolor=resolved_ec,
                edgewidth=resolved_ew,
                alpha=eff_alpha,
                label=lbl_str,
                zorder=zorder,
            )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return _ArtistHandle(
                self,
                kind="marker",
                label=lbl_str,
                color=use_col,
                edgecolor=resolved_ec,
                sizes=eff_s,
                alpha=eff_alpha,
            )

        x_2d = (
            np.asarray(x_probe, dtype=np.float64)
            if (x_probe is not None and x_probe.ndim == 2)
            else None
        )
        x_1d = (
            np.arange(y_2d.shape[0], dtype=np.float64)
            if (x_probe is None or x_2d is not None)
            else np.asarray(x_probe, dtype=np.float64).ravel()
        )
        ncols = min(x_2d.shape[1], y_2d.shape[1]) if x_2d is not None else y_2d.shape[1]
        s_2d = (
            np.asarray(eff_s, dtype=np.float64)
            if (eff_s is not None and np.asarray(eff_s).ndim == 2)
            else None
        )
        c_2d = (
            c_values
            if (
                c_values is not None
                and c_values.ndim == 2
                and c_values.shape == y_2d.shape
            )
            else None
        )
        mappable: Mappable | None = None
        for col_idx in range(ncols):
            cx = x_2d[:, col_idx] if x_2d is not None else x_1d
            cy = y_2d[:, col_idx]
            cyc_s = sc_cycle_prop(col_idx, "sizes", "s", "size", "markersize", "ms")
            cs = (
                s_2d[:, col_idx]
                if s_2d is not None
                else (float(cyc_s) if (eff_s is None and cyc_s is not None) else eff_s)
            )
            cc = c_2d[:, col_idx] if c_2d is not None else None
            col_color = (
                resolved_color
                if resolved_color is not None
                else sc_cycle_prop(col_idx, "color")
            )
            col_mk = marker if marker is not None else sc_cycle_prop(col_idx, "marker")
            cyc_ec = sc_cycle_prop(
                col_idx, "edgecolors", "edgecolor", "ec", "markeredgecolor"
            )
            col_ec = (
                resolved_ec
                if resolved_ec is not None
                else (str(_coerce_single_color(cyc_ec)) if cyc_ec is not None else None)
            )
            col_ew = (
                resolved_ew
                if resolved_ew is not None
                else sc_cycle_prop(col_idx, "linewidths", "linewidth", "lw")
            )
            if col_ec is not None and col_ew is None:
                col_ew = 0.8
            cyc_a = sc_cycle_prop(col_idx, "alpha")
            col_alpha = float(cyc_a) if cyc_a is not None else eff_alpha
            if cc is not None:
                mappable = scatter_mappable(cc)
                use_cmap: str | None = mappable.colormap
                use_vmin: float | None = mappable.vmin
                use_vmax: float | None = mappable.vmax
            else:
                use_cmap = (
                    self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
                    if (raw_cmap is not None or cmap_kw)
                    else None
                )
                use_vmin, use_vmax = self._apply_norm_and_bounds(norm, vmin, vmax)
            self._handle.add_scatter(
                self._id,
                cx,
                cy,
                sizes=cs,
                color=col_color,
                c_values=cc,
                colormap=use_cmap,
                vmin=use_vmin,
                vmax=use_vmax,
                marker=col_mk,
                edgecolor=col_ec,
                edgewidth=col_ew,
                alpha=col_alpha,
                label=eff_label
                if (col_idx == 0 and isinstance(eff_label, str))
                else None,
                zorder=zorder,
            )
        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return (
            mappable
            if mappable is not None
            else _ArtistHandle(
                self,
                kind="marker",
                color=resolved_color,
                edgecolor=resolved_ec,
                sizes=eff_s,
                alpha=eff_alpha,
            )
        )

    def _scatter_emit_grouped(
        self,
        *,
        data: Any,
        x: Any,
        y: Any,
        hue: Any,
        by: Any,
        c_values: Any,
        eff_s: Any,
        per_point_str_colors: list[str] | None,
        resolved_color: Any,
        resolved_ec: str | None,
        resolved_ew: float | None,
        eff_alpha: float,
        eff_label: Any,
        marker: str | None,
        inbounds: bool | None,
        raw_cmap: Any,
        cmap_kw: dict[str, Any] | None,
        norm: Any,
        vmin: float | None,
        vmax: float | None,
        zorder: int | None,
        sc_cycle_prop: Any,
        scatter_mappable: Any,
        colorbar: Any,
        colorbar_kw: dict[str, Any] | None,
        legend: Any,
        legend_kw: dict[str, Any] | None,
    ) -> Mappable | _ArtistHandle:
        """Emit 1D / grouped hue scatter points with RGB(A), string-color, inbounds, and NaN support."""
        groups = extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        mappable: Mappable | None = None

        hue_masks: list[np.ndarray] | None = None
        if (hue is not None or by is not None) and (
            c_values is not None or (eff_s is not None and not np.isscalar(eff_s))
        ):
            hue_key = hue if hue is not None else by
            hue_arr = extract_1d_values(data=data, key_or_values=hue_key)
            hue_list = hue_arr.tolist()
            hue_levels = list(dict.fromkeys(hue_list))
            cand_masks = [
                np.array([v == lvl for v in hue_list], dtype=bool) for lvl in hue_levels
            ]
            if len(cand_masks) == len(groups):
                hue_masks = cand_masks

        if c_values is not None and hue_masks is not None:
            c_slices = [c_values[m] for m in hue_masks]
        else:
            c_slices = [c_values] * len(groups)

        if eff_s is not None and not np.isscalar(eff_s) and hue_masks is not None:
            s_full = _to_float_array(eff_s).ravel()
            if s_full.size == hue_masks[0].size:
                s_slices: list[Any] = [s_full[m] for m in hue_masks]
            else:
                s_slices = [eff_s] * len(groups)
        else:
            s_slices = [eff_s] * len(groups)

        last_color = resolved_color
        last_series_idx: int | None = None
        last_offsets: np.ndarray | None = None
        for idx, ((hue_label, grp), grp_c, grp_eff_s) in enumerate(
            zip(groups, c_slices, s_slices)
        ):
            gx = grp["x"]
            gy = grp["y"]
            if gx is None or gy is None:
                raise ValueError("scatter() requires both x and y data")
            x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
            y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
            self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)
            if gx is not None:
                self._apply_temporal_x_ticks(gx, x_num, x_dt)

            x_arr_f = _to_float_array(x_num).ravel()
            y_arr_f = _to_float_array(y_num).ravel()

            grp_label = (
                str(hue_label)
                if hue_label is not None
                else (
                    eff_label
                    if isinstance(eff_label, str) or eff_label is None
                    else str(eff_label)
                )
            )
            grp_color = (
                resolved_color
                if resolved_color is not None
                else sc_cycle_prop(idx, "color")
            )
            grp_mk = marker if marker is not None else sc_cycle_prop(idx, "marker")
            cyc_ec = sc_cycle_prop(
                idx, "edgecolors", "edgecolor", "ec", "markeredgecolor"
            )
            grp_ec = (
                resolved_ec
                if resolved_ec is not None
                else (str(_coerce_single_color(cyc_ec)) if cyc_ec is not None else None)
            )
            grp_ew = (
                resolved_ew
                if resolved_ew is not None
                else sc_cycle_prop(idx, "linewidths", "linewidth", "lw")
            )
            if grp_ec is not None and grp_ew is None:
                grp_ew = 0.8
            cyc_s = sc_cycle_prop(idx, "sizes", "s", "size", "markersize", "ms")
            grp_s = (
                float(cyc_s) if (grp_eff_s is None and cyc_s is not None) else grp_eff_s
            )
            cyc_a = sc_cycle_prop(idx, "alpha")
            grp_alpha = float(cyc_a) if cyc_a is not None else eff_alpha
            last_color = grp_color

            # Handle 2D (N, 3|4) RGB/RGBA color array passed via c=
            eff_grp_c = grp_c
            if (
                grp_c is not None
                and grp_c.ndim == 2
                and grp_c.shape[0] == x_arr_f.size
                and grp_c.shape[1] in (3, 4)
            ):
                eff_grp_c = None
                import warnings as _warnings

                _warnings.warn(
                    "scatter() received RGB(A) color array for c=; ignoring cmap.",
                    UserWarning,
                    stacklevel=3,
                )
                s_vec = (
                    np.broadcast_to(_to_float_array(grp_s).ravel(), (x_arr_f.size,))
                    if grp_s is not None and np.asarray(grp_s).size == x_arr_f.size
                    else None
                )
                by_hex: dict[tuple[str, float], list[int]] = {}
                for pi in range(x_arr_f.size):
                    row = grp_c[pi]
                    a_i = (
                        float(row[3]) * grp_alpha if grp_c.shape[1] == 4 else grp_alpha
                    )
                    hx = rgba_to_hex(
                        (float(row[0]), float(row[1]), float(row[2])),
                        include_alpha=False,
                    )
                    by_hex.setdefault((hx, round(a_i, 4)), []).append(pi)
                last_series_idx = self._current_series_count()
                last_offsets = (
                    np.column_stack([x_arr_f, y_arr_f])
                    if x_arr_f.size > 0
                    else np.empty((0, 2))
                )
                for k_i, ((hx, a_i), pt_idxs) in enumerate(by_hex.items()):
                    sub_s = s_vec[pt_idxs] if s_vec is not None else grp_s
                    self._handle.add_scatter(
                        self._id,
                        x_arr_f[pt_idxs],
                        y_arr_f[pt_idxs],
                        sizes=sub_s,
                        color=hx,
                        c_values=None,
                        colormap=None,
                        vmin=None,
                        vmax=None,
                        marker=grp_mk,
                        edgecolor=grp_ec,
                        edgewidth=grp_ew,
                        alpha=float(a_i),
                        label=grp_label if k_i == 0 else None,
                        zorder=zorder,
                    )
                continue

            # Handle per-point string color list (e.g. c=["red", "blue", ...])
            if (
                per_point_str_colors is not None
                and len(per_point_str_colors) == x_arr_f.size
                and eff_grp_c is None
            ):
                s_vec = (
                    np.broadcast_to(_to_float_array(grp_s).ravel(), (x_arr_f.size,))
                    if grp_s is not None and np.asarray(grp_s).size == x_arr_f.size
                    else None
                )
                by_col: dict[str, list[int]] = {}
                for pi, c_str in enumerate(per_point_str_colors):
                    by_col.setdefault(c_str, []).append(pi)
                last_series_idx = self._current_series_count()
                last_offsets = (
                    np.column_stack([x_arr_f, y_arr_f])
                    if x_arr_f.size > 0
                    else np.empty((0, 2))
                )
                for k_i, (c_str, pt_idxs) in enumerate(by_col.items()):
                    sub_s = s_vec[pt_idxs] if s_vec is not None else grp_s
                    self._handle.add_scatter(
                        self._id,
                        x_arr_f[pt_idxs],
                        y_arr_f[pt_idxs],
                        sizes=sub_s,
                        color=c_str,
                        c_values=None,
                        colormap=None,
                        vmin=None,
                        vmax=None,
                        marker=grp_mk,
                        edgecolor=grp_ec,
                        edgewidth=grp_ew,
                        alpha=grp_alpha,
                        label=grp_label if k_i == 0 else None,
                        zorder=zorder,
                    )
                continue

            # inbounds=True: compute auto vmin/vmax (and unset axis limits) only from in-bounds points
            eff_inbounds = bool(inbounds) if inbounds is not None else False
            c_for_style = eff_grp_c
            if eff_inbounds and (self._user_xlim or self._user_ylim):
                ib_mask = np.isfinite(x_arr_f) & np.isfinite(y_arr_f)
                if self._user_xlim:
                    xlo, xhi = self.get_xlim()
                    lo_x, hi_x = min(xlo, xhi), max(xlo, xhi)
                    ib_mask &= (x_arr_f >= lo_x) & (x_arr_f <= hi_x)
                if self._user_ylim:
                    ylo, yhi = self.get_ylim()
                    lo_y, hi_y = min(ylo, yhi), max(ylo, yhi)
                    ib_mask &= (y_arr_f >= lo_y) & (y_arr_f <= hi_y)
                if np.any(ib_mask):
                    if eff_grp_c is not None and eff_grp_c.size == ib_mask.size:
                        c_for_style = eff_grp_c[ib_mask]
                    if self._user_xlim and not self._user_ylim:
                        sub_y = y_arr_f[ib_mask]
                        ymin_ib, ymax_ib = float(np.min(sub_y)), float(np.max(sub_y))
                        pad_y = 0.05 * max(1e-12, ymax_ib - ymin_ib)
                        self._handle.format_axes(
                            self._id, ylim=(ymin_ib - pad_y, ymax_ib + pad_y)
                        )
                    elif self._user_ylim and not self._user_xlim:
                        sub_x = x_arr_f[ib_mask]
                        xmin_ib, xmax_ib = float(np.min(sub_x)), float(np.max(sub_x))
                        pad_x = 0.05 * max(1e-12, xmax_ib - xmin_ib)
                        self._handle.format_axes(
                            self._id, xlim=(xmin_ib - pad_x, xmax_ib + pad_x)
                        )

            if eff_grp_c is not None:
                mappable = scatter_mappable(c_for_style)
                use_cmap = mappable.colormap
                use_vmin = mappable.vmin
                use_vmax = mappable.vmax
            else:
                use_cmap = (
                    self._register_cmap(raw_cmap, cmap_kw=cmap_kw)
                    if (raw_cmap is not None or cmap_kw)
                    else None
                )
                use_vmin, use_vmax = self._apply_norm_and_bounds(norm, vmin, vmax)

            fin_xy = np.isfinite(x_arr_f) & np.isfinite(y_arr_f)
            scatter_source_len: int | None = None
            scatter_source_indices: list[int] | None = None
            if x_arr_f.size > 0 and not np.all(fin_xy):
                scatter_source_len = int(x_arr_f.size)
                scatter_source_indices = [int(i) for i in np.flatnonzero(fin_xy)]
                x_emit = x_arr_f[fin_xy]
                y_emit = y_arr_f[fin_xy]
                c_emit = (
                    eff_grp_c[fin_xy]
                    if (eff_grp_c is not None and eff_grp_c.size == fin_xy.size)
                    else eff_grp_c
                )
                s_emit = (
                    np.asarray(grp_s, dtype=np.float64).ravel()[fin_xy]
                    if (grp_s is not None and np.asarray(grp_s).size == fin_xy.size)
                    else grp_s
                )
            else:
                x_emit, y_emit, c_emit, s_emit = x_arr_f, y_arr_f, eff_grp_c, grp_s

            last_series_idx = self._current_series_count()
            last_offsets = (
                np.column_stack([x_emit, y_emit])
                if x_emit.size > 0
                else np.empty((0, 2))
            )
            eff_ew_f = None if grp_ew is None else float(np.asarray(grp_ew).ravel()[0])
            eff_alpha_f = (
                float(np.asarray(grp_alpha).ravel()[0])
                if grp_alpha is not None
                else 1.0
            )
            s_arg = (
                float(np.asarray(s_emit, dtype=np.float64).ravel()[0])
                if (isinstance(s_emit, np.ndarray) and s_emit.size == 1)
                else s_emit
            )
            self._handle.add_scatter(
                self._id,
                x_emit,
                y_emit,
                sizes=s_arg,
                color=grp_color,
                c_values=c_emit,
                colormap=use_cmap,
                vmin=use_vmin,
                vmax=use_vmax,
                marker=grp_mk,
                edgecolor=grp_ec,
                edgewidth=eff_ew_f,
                alpha=eff_alpha_f,
                label=grp_label,
                zorder=zorder,
                source_len=scatter_source_len,
                source_indices=scatter_source_indices,
            )

        self._maybe_add_guides(
            mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        if mappable is not None:
            return mappable
        handle = _ArtistHandle(
            self,
            kind="marker",
            label=eff_label
            if isinstance(eff_label, str) or eff_label is None
            else str(eff_label),
            color=last_color,
            edgecolor=resolved_ec,
            sizes=eff_s,
            alpha=eff_alpha,
            series_idx=last_series_idx,
            offsets=last_offsets,
        )
        self.collections.append(handle)
        return handle

    def scatter(
        self,
        *args: Any,
        x: Any = None,
        y: Any = None,
        s: Any = None,
        c: Any = None,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: Any = None,
        fc: Any = None,
        facecolor: Any = None,
        facecolors: Any = None,
        cmap: Any = None,
        colormap: Any = None,
        cmap_kw: dict[str, Any] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        vcenter: float | None = None,
        norm: Any = None,
        norm_kw: dict[str, Any] | None = None,
        levels: Any = None,
        values: Any = None,
        discrete: bool | None = None,
        robust: bool | float | tuple[float, float] | None = None,
        symmetric: bool = False,
        positive: bool = False,
        negative: bool = False,
        nozero: bool = False,
        extend: str | None = None,
        marker: str | None = None,
        ec: Any = None,
        edgecolor: Any = None,
        edgecolors: Any = None,
        edgewidth: float | None = None,
        linewidths: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        size: Any = None,
        sizes: Any = None,
        ms: Any = None,
        markersize: Any = None,
        area_size: bool | None = None,
        absolute_size: bool | None = None,
        smin: float | None = None,
        smax: float | None = None,
        inbounds: bool | None = None,
        alpha: Any = 1.0,
        label: Any = None,
        labels: Any = None,
        transform: Any = None,
        zorder: int | None = None,
        means: bool = False,
        medians: bool = False,
        mean: bool = False,
        median: bool = False,
        barstds: Any = None,
        boxstds: Any = None,
        shadestds: Any = None,
        fadestds: Any = None,
        barstd: Any = None,
        boxstd: Any = None,
        shadestd: Any = None,
        fadestd: Any = None,
        barpctiles: Any = None,
        boxpctiles: Any = None,
        shadepctiles: Any = None,
        fadepctiles: Any = None,
        barpctile: Any = None,
        boxpctile: Any = None,
        shadepctile: Any = None,
        fadepctile: Any = None,
        cycle: Any = None,
        cycle_kw: dict[str, Any] | None = None,
        colorbar: Any = None,
        colorbar_kw: dict[str, Any] | None = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        rasterize: bool = False,
        **extra_kwargs: Any,
    ) -> Mappable | _ArtistHandle:
        r"""Draw a 2D (or ternary barycentric) scatter plot with color, size, and group mapping.

        Supports Matplotlib positional ``(x, y[, s[, c]])``, DataFrame
        ``data``/``hue``/``by`` grouping, continuous or discrete colormap
        encoding, marker area rescaling, column-wise uncertainty overlays, and
        pure-Rust ``rasterize=True`` datashading for millions of points.

        Parameters
        ----------
        *args : Any
            Positional coordinates ``(x, y)``, ``(x, y, s)``, or
            ``(x, y, s, c)`` (or ternary ``(t, l, r)`` on ternary axes).
        x : array-like, str, or None, optional
            1D x-coordinates or DataFrame column name when ``data`` is given.
        y : array-like, str, or None, optional
            1D y-coordinates or DataFrame column name when ``data`` is given.
        s : float, array-like, str, or None, optional
            Marker area(s) in points squared (scalar, per-point array, or
            column name in ``data``).
        c : str, sequence of str, array-like of float, or None, optional
            Single color, per-point color strings, or numeric scalar values
            mapped through ``cmap`` and ``norm``.
        data : DataFrame or mapping of str to array-like, optional
            Tabular container resolving ``x``, ``y``, ``s``, ``c``, ``hue``,
            and ``by`` column names.
        hue : str or array-like or None, optional
            Categorical grouping variable splitting points into color-cycled
            series.
        by : str or array-like or None, optional
            Alias for ``hue`` specifying the categorical grouping variable.
        color : str, sequence of str, or None, optional
            Uniform or per-series marker fill color when ``c`` is not numeric.
        fc : str, sequence of str, or None, optional
            Short alias for ``facecolor`` specifying marker fill color(s).
        facecolor : str, sequence of str, or None, optional
            Explicit marker face color(s) overriding ``color``.
        facecolors : str, sequence of str, or None, optional
            Plural Matplotlib alias for ``facecolor`` specifying marker fills.
        cmap : str, Colormap, or None, optional
            Colormap mapping numeric ``c`` values to marker colors.
        colormap : str, Colormap, or None, optional
            Long alias for ``cmap`` specifying the colormap.
        cmap_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to :class:`~plotato.colors.Colormap`.
        vmin : float or None, optional
            Lower normalization bound for numeric ``c``.
        vmax : float or None, optional
            Upper normalization bound for numeric ``c``.
        vcenter : float or None, optional
            Diverging midpoint value for two-slope color normalization.
        norm : Normalize, str, or None, optional
            Color normalizer instance or name (e.g. ``'log'``, ``LogNorm``).
        norm_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing a named ``norm``.
        levels : int, sequence of float, or None, optional
            Discrete color level count or explicit monotonic level edges.
        values : sequence of float or None, optional
            Explicit discrete level centers (UltraPlot compatibility alias for
            ``levels``).
        discrete : bool or None, optional
            Whether to quantize continuous ``cmap`` values into discrete levels.
        robust : bool, float, or tuple of (float, float) or None, optional
            Compute color limits from robust percentiles (e.g. 2nd-98th) to
            reduce outlier sensitivity.
        symmetric : bool, default False
            Center color limits symmetrically around ``0`` or ``vcenter``.
        positive : bool, default False
            Restrict automatically derived color limits to non-negative values.
        negative : bool, default False
            Restrict automatically derived color limits to non-positive values.
        nozero : bool, default False
            Omit ``0`` from discrete auto-generated contour/color levels.
        extend : {'neither', 'both', 'min', 'max'} or None, optional
            Out-of-range colorbar extension arrows for color-mapped scatters.
        marker : str or None, optional
            Marker glyph symbol (e.g. ``'o'``, ``'s'``, ``'^'``, ``'D'``,
            ``'x'``).
        ec : str, sequence of str, or None, optional
            Short alias for ``edgecolor`` specifying marker outline color(s).
        edgecolor : str, sequence of str, or None, optional
            Marker outline stroke color (single string or per-point sequence).
        edgecolors : str, sequence of str, or None, optional
            Plural Matplotlib alias for ``edgecolor`` specifying outline colors.
        edgewidth : float or None, optional
            Marker outline stroke width in points.
        linewidths : float or None, optional
            Plural Matplotlib alias for ``edgewidth`` in points.
        linewidth : float or None, optional
            Alias for ``edgewidth`` in points.
        lw : float or None, optional
            Short alias for ``edgewidth`` in points.
        size : float or array-like or None, optional
            UltraPlot alias for ``s`` specifying marker size(s).
        sizes : float or array-like or None, optional
            Plural alias for ``s`` specifying marker size(s).
        ms : float or array-like or None, optional
            Marker diameter(s) in points (squared internally into area).
        markersize : float or array-like or None, optional
            Long alias for ``ms`` specifying marker diameter(s) in points.
        area_size : bool or None, optional
            If ``True``, treat ``s``/``size`` strictly as marker area in
            ``pt^2`` rather than linear diameter.
        absolute_size : bool or None, optional
            If ``True``, use ``s`` values directly without rescaling into
            ``[smin, smax]``.
        smin : float or None, optional
            Minimum marker size in ``pt^2`` when rescaling array ``s`` values.
        smax : float or None, optional
            Maximum marker size in ``pt^2`` when rescaling array ``s`` values.
        inbounds : bool or None, optional
            Restrict color-limit auto-scaling to points within explicit axes
            bounds.
        alpha : float or sequence of float, default 1.0
            Marker opacity in ``[0, 1]`` (scalar float or per-point sequence).
        label : str or sequence of str or None, optional
            Legend label string (or per-group sequence of labels) for scatter series.
        labels : sequence of str or None, optional
            Explicit per-group legend labels overriding ``label``.
        transform : Transform or str or None, optional
            Coordinate transform (e.g. ``ax.transAxes`` or geo CRS) applied to
            point positions.
        zorder : int or None, optional
            Drawing order relative to other artists.
        means : bool, default False
            Aggregate 2D replicate arrays by column mean.
        medians : bool, default False
            Aggregate 2D replicate arrays by column median.
        mean : bool, default False
            Singular alias for ``means``.
        median : bool, default False
            Singular alias for ``medians``.
        barstds : bool, float, or tuple, optional
            Draw standard-deviation error bars around aggregated means/medians.
        boxstds : bool, float, or tuple, optional
            Draw standard-deviation boxes around aggregated means/medians.
        shadestds : bool, float, or tuple, optional
            Draw shaded standard-deviation bands around aggregated points.
        fadestds : bool, float, or tuple, optional
            Draw lighter outer standard-deviation bands around aggregated points.
        barstd : bool, float, or tuple, optional
            Singular alias for ``barstds`` standard-deviation error bars.
        boxstd : bool, float, or tuple, optional
            Singular alias for ``boxstds`` standard-deviation boxes.
        shadestd : bool, float, or tuple, optional
            Singular alias for ``shadestds`` shaded standard-deviation bands.
        fadestd : bool, float, or tuple, optional
            Singular alias for ``fadestds`` outer standard-deviation bands.
        barpctiles : bool, float, or tuple, optional
            Draw percentile error bars around aggregated means/medians.
        boxpctiles : bool, float, or tuple, optional
            Draw percentile boxes around aggregated means/medians.
        shadepctiles : bool, float, or tuple, optional
            Draw shaded percentile envelopes around aggregated points.
        fadepctiles : bool, float, or tuple, optional
            Draw lighter outer percentile envelopes around aggregated points.
        barpctile : bool, float, or tuple, optional
            Singular alias for ``barpctiles`` percentile error bars.
        boxpctile : bool, float, or tuple, optional
            Singular alias for ``boxpctiles`` percentile boxes.
        shadepctile : bool, float, or tuple, optional
            Singular alias for ``shadepctiles`` shaded percentile bands.
        fadepctile : bool, float, or tuple, optional
            Singular alias for ``fadepctiles`` outer percentile bands.
        cycle : str, sequence of str, or Cycle, optional
            Custom property/color cycle applied across grouped scatter series.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building ``cycle``.
        colorbar : bool, str, or None, optional
            If truthy (or location string like ``'r'``), attach a colorbar for
            numeric ``c`` or ``rasterize=True``.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        rasterize : bool, default False
            When ``True``, delegate to :meth:`datashade` with ``kind="points"``
            for high-speed pure-Rust raster aggregation of millions of points.
        **extra_kwargs : Any
            Additional UltraPlot/Matplotlib scatter keyword arguments.

        Returns
        -------
        Mappable or _ArtistHandle
            :class:`~plotato.axes.Mappable` when ``c`` is numeric or
            ``rasterize=True`` (usable with ``colorbar``), otherwise an artist
            handle.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(7)
        >>> x = rng.normal(0.0, 1.0, size=180)
        >>> y = 0.7 * x + rng.normal(0.0, 0.55, size=180)
        >>> temp = np.hypot(x, y)
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=3.2)
        >>> m = ax.scatter(x, y, s=34.0, c=temp, cmap="viridis", alpha=0.88, colorbar="r",
        ...                colorbar_kw={"label": "Radial distance ($r$)"})
        >>> ax.format(xlabel="Component 1 ($x_1$)", ylabel="Component 2 ($x_2$)")
        >>> fig.save("scatter_radial_field.svg")
        """
        if zorder is not None and not isinstance(zorder, bool):
            zorder = round(float(zorder))
        if inbounds:
            self._handle.format_axes(self._id, inbounds=True)
        if rasterize:
            return self._scatter_rasterize(
                args,
                x=x,
                y=y,
                c=c,
                data=data,
                color=color,
                cmap=cmap,
                colormap=colormap,
                vmin=vmin,
                vmax=vmax,
                norm=norm,
                values=values,
                alpha=alpha,
                label=label,
                labels=labels,
                zorder=zorder,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
                extra_kwargs=extra_kwargs,
            )

        x, y, s, c, auto_x_from_1arg = self._scatter_parse_positional_args(
            args, data=data, x=x, y=y, s=s, c=c
        )

        raw_cmap = cmap if cmap is not None else colormap
        eff_ec = (
            edgecolor
            if edgecolor is not None
            else (edgecolors if edgecolors is not None else ec)
        )
        eff_ec_coerced = _coerce_single_color(eff_ec)
        resolved_ec = (
            None
            if (eff_ec_coerced is None or str(eff_ec_coerced).strip().lower() == "none")
            else str(eff_ec_coerced)
        )
        resolved_ew = (
            edgewidth
            if edgewidth is not None
            else (
                linewidths
                if linewidths is not None
                else (linewidth if linewidth is not None else lw)
            )
        )
        eff_fc = (
            fc
            if fc is not None
            else (facecolor if facecolor is not None else facecolors)
        )
        eff_label = labels if labels is not None else label
        sc_n_hint = 1
        if data is None and hue is None and by is None and y is not None:
            sy_pr = np.asarray(y)
            if sy_pr.ndim == 2:
                sc_n_hint = int(sy_pr.shape[1])
        sc_cycle_info = self._resolve_call_cycle_entries(
            cycle, cycle_kw, n_items=sc_n_hint
        )
        sc_call_entries: list[dict[str, Any]] | None = (
            sc_cycle_info[0] if sc_cycle_info is not None else None
        )
        sc_call_offset: int = sc_cycle_info[1] if sc_cycle_info is not None else 0
        call_colors: list[str] | None = (
            [str(e["color"]) for e in sc_call_entries if "color" in e]
            if sc_call_entries is not None
            else None
        ) or None

        def _sc_cycle_prop(idx_i: int, *keys: str) -> Any:
            if sc_call_entries is None:
                return None
            ent = sc_call_entries[(sc_call_offset + idx_i) % len(sc_call_entries)]
            for k in keys:
                if k in ent and ent[k] is not None:
                    return ent[k]
            return None

        eff_s = self._scatter_resolve_sizes(
            data=data,
            s=s,
            size=size,
            sizes=sizes,
            ms=ms,
            markersize=markersize,
            area_size=area_size,
            absolute_size=absolute_size,
            smin=smin,
            smax=smax,
            sc_call_entries=sc_call_entries,
        )
        if isinstance(alpha, (list, tuple, np.ndarray)):
            a_arr = np.asarray(alpha, dtype=np.float64).ravel()
            eff_alpha = float(np.nanmean(a_arr)) if a_arr.size > 0 else 1.0
        else:
            eff_alpha = float(alpha)

        resolved_color, c_values, per_point_str_colors = self._scatter_resolve_colors(
            data=data, c=c, color=color, eff_fc=eff_fc
        )

        eff_means = bool(means or mean)
        eff_medians = bool(medians or median)
        eff_barstds = barstds if barstds is not None else barstd
        eff_boxstds = boxstds if boxstds is not None else boxstd
        eff_shadestds = shadestds if shadestds is not None else shadestd
        eff_fadestds = fadestds if fadestds is not None else fadestd
        eff_barpctiles = barpctiles if barpctiles is not None else barpctile
        eff_boxpctiles = boxpctiles if boxpctiles is not None else boxpctile
        eff_shadepctiles = shadepctiles if shadepctiles is not None else shadepctile
        eff_fadepctiles = fadepctiles if fadepctiles is not None else fadepctile

        def _scatter_mappable(vals: Any) -> Mappable:
            m_obj = self._resolve_2d_style(
                vals,
                cmap=raw_cmap,
                cmap_kw=cmap_kw,
                norm=norm,
                norm_kw=norm_kw,
                levels=levels,
                values_centers=values,
                discrete=discrete,
                vmin=vmin,
                vmax=vmax,
                vcenter=vcenter,
                robust=robust,
                symmetric=symmetric,
                positive=positive,
                negative=negative,
                nozero=nozero,
                extend=extend,
                default_discrete=False,
            )
            m_obj._array = np.asarray(vals, dtype=np.float64)
            m_obj._sizes = eff_s
            m_obj._edgecolors = (
                np.empty((0, 4), dtype=np.float64) if resolved_ec is None else None
            )
            return m_obj

        transformed_res = self._scatter_emit_wcs_or_transformed(
            x=x,
            y=y,
            transform=transform,
            c_values=c_values,
            scatter_mappable=_scatter_mappable,
            raw_cmap=raw_cmap,
            cmap_kw=cmap_kw,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
            resolved_color=resolved_color,
            call_colors=call_colors,
            eff_s=eff_s,
            marker=marker,
            resolved_ec=resolved_ec,
            resolved_ew=resolved_ew,
            eff_alpha=eff_alpha,
            eff_label=eff_label,
            zorder=zorder,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        if transformed_res is not None:
            return transformed_res

        has_stat_reduction = bool(eff_means or eff_medians) or any(
            v is not None and v is not False
            for v in (
                eff_barstds,
                eff_boxstds,
                eff_shadestds,
                eff_fadestds,
                eff_barpctiles,
                eff_boxpctiles,
                eff_shadepctiles,
                eff_fadepctiles,
            )
        )
        if data is None and hue is None and by is None and y is not None:
            y_arr = np.asarray(y)
            if y_arr.ndim == 2:
                return self._scatter_emit_2d_y(
                    x=x,
                    y_2d=np.asarray(y_arr, dtype=np.float64),
                    auto_x_from_1arg=auto_x_from_1arg,
                    has_stat_reduction=has_stat_reduction,
                    eff_means=eff_means,
                    eff_medians=eff_medians,
                    eff_barstds=eff_barstds,
                    eff_boxstds=eff_boxstds,
                    eff_shadestds=eff_shadestds,
                    eff_fadestds=eff_fadestds,
                    eff_barpctiles=eff_barpctiles,
                    eff_boxpctiles=eff_boxpctiles,
                    eff_shadepctiles=eff_shadepctiles,
                    eff_fadepctiles=eff_fadepctiles,
                    eff_s=eff_s,
                    c_values=c_values,
                    scatter_mappable=_scatter_mappable,
                    sc_cycle_prop=_sc_cycle_prop,
                    resolved_color=resolved_color,
                    call_colors=call_colors,
                    raw_cmap=raw_cmap,
                    cmap_kw=cmap_kw,
                    norm=norm,
                    vmin=vmin,
                    vmax=vmax,
                    marker=marker,
                    resolved_ec=resolved_ec,
                    resolved_ew=resolved_ew,
                    eff_alpha=eff_alpha,
                    eff_label=eff_label,
                    zorder=zorder,
                    colorbar=colorbar,
                    colorbar_kw=colorbar_kw,
                    legend=legend,
                    legend_kw=legend_kw,
                )

        return self._scatter_emit_grouped(
            data=data,
            x=x,
            y=y,
            hue=hue,
            by=by,
            c_values=c_values,
            eff_s=eff_s,
            per_point_str_colors=per_point_str_colors,
            resolved_color=resolved_color,
            resolved_ec=resolved_ec,
            resolved_ew=resolved_ew,
            eff_alpha=eff_alpha,
            eff_label=eff_label,
            marker=marker,
            inbounds=inbounds,
            raw_cmap=raw_cmap,
            cmap_kw=cmap_kw,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
            zorder=zorder,
            sc_cycle_prop=_sc_cycle_prop,
            scatter_mappable=_scatter_mappable,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )

    def scatterx(self, y: Any, x: Any = None, **kwargs: Any) -> Mappable | Axes:
        r"""Draw a 2D scatter plot with swapped positional order ``(y, x)``.

        Convenience counterpart to :meth:`scatter` where the first positional
        argument provides vertical coordinates ``y`` (useful for depth/altitude
        scatter profiles).

        Parameters
        ----------
        y : array-like
            Vertical y-coordinates (or plotted against ``x = arange(len(y))``
            when ``x`` is ``None``).
        x : array-like or None, optional
            Horizontal x-coordinates matching ``y``.
        **kwargs : Any
            Additional styling and color-mapping arguments forwarded to
            :meth:`scatter`.

        Returns
        -------
        Mappable or _ArtistHandle
            Handle returned by :meth:`scatter`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(12)
        >>> depth = np.linspace(5.0, 180.0, 45)
        >>> oxygen = 260.0 - 0.9 * depth + rng.normal(0.0, 12.0, size=depth.size)
        >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.6)
        >>> ax.scatterx(depth, oxygen, s=28.0, color="#1d4ed8", alpha=0.85)
        >>> ax.format(xlabel="Dissolved O$_2$ ($c$, umol/kg)", ylabel="Depth ($z$, m)", yreverse=True)
        >>> fig.save("scatterx_oxygen_depth.svg")
        """
        if x is None:
            y_arr = np.asarray(y)
            x_arr = np.arange(len(y_arr), dtype=np.float64)
            return self.scatter(x_arr, y, **kwargs)
        return self.scatter(x, y, **kwargs)

    def errorbar(
        self,
        x: Any,
        y: Any,
        yerr: Any = None,
        xerr: Any = None,
        fmt: str = "",
        *,
        ecolor: str | None = None,
        elinewidth: float | None = None,
        capsize: float = 3.0,
        capthick: float | None = None,
        linestyle: Any = None,
        ls: Any = None,
        data: Any = None,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        mfc: str | None = None,
        markerfacecolor: str | None = None,
        mec: str | None = None,
        markeredgecolor: str | None = None,
        mew: float | None = None,
        markeredgewidth: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        r"""Plot data points with symmetric or asymmetric horizontal and/or vertical error bars.

        Draws central markers/lines (controlled by ``fmt``, ``marker``, and
        ``linestyle``) together with vertical ``yerr`` and/or horizontal
        ``xerr`` whiskers and end caps.

        Parameters
        ----------
        x : 1D array-like or str
            Horizontal coordinates of length ``N`` (or column name when
            ``data`` is supplied).
        y : 1D array-like or str
            Vertical coordinates of length ``N`` (or column name when ``data``
            is supplied).
        yerr : float, 1D array-like, 2D array-like of shape ``(2, N)``, or None, optional
            Vertical uncertainty extents: scalar, symmetric ``(N,)``, or
            asymmetric ``(lower, upper)`` of shape ``(2, N)``.
        xerr : float, 1D array-like, 2D array-like of shape ``(2, N)``, or None, optional
            Horizontal uncertainty extents: scalar, symmetric ``(N,)``, or
            asymmetric ``(left, right)`` of shape ``(2, N)``.
        fmt : str, default ''
            Matplotlib format string controlling color, marker, and line style
            (e.g. ``'o'``, ``'r--s'``, ``'none'``).
        ecolor : str or None, optional
            Stroke color for error bar stems and caps (defaults to data color).
        elinewidth : float or None, optional
            Stroke width in points for error bar stems.
        capsize : float, default 3.0
            Half-length in points of perpendicular error bar end caps.
        capthick : float or None, optional
            Stroke width in points for error bar end caps.
        linestyle : str, tuple, or None, optional
            Line dash style connecting data points (e.g. ``'-'``, ``'--'``,
            ``'none'``).
        ls : str, tuple, or None, optional
            Short alias for ``linestyle`` controlling connecting line dashes.
        data : DataFrame or mapping of str to array-like, optional
            Tabular container resolving string column names for ``x`` and ``y``.
        color : str or None, optional
            Color string for data markers and connecting line.
        c : str or None, optional
            Short alias for ``color``.
        linewidth : float or None, optional
            Stroke width in points for the connecting data line.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        marker : str or None, optional
            Marker glyph drawn at each ``(x, y)`` data point.
        markersize : float or None, optional
            Marker diameter in points.
        ms : float or None, optional
            Short alias for ``markersize`` in points.
        mfc : str or None, optional
            Short alias for ``markerfacecolor``.
        markerfacecolor : str or None, optional
            Fill color inside vertex markers.
        mec : str or None, optional
            Short alias for ``markeredgecolor``.
        markeredgecolor : str or None, optional
            Outline stroke color around vertex markers.
        mew : float or None, optional
            Short alias for ``markeredgewidth`` in points.
        markeredgewidth : float or None, optional
            Outline stroke width in points around vertex markers.
        alpha : float, default 1.0
            Opacity of markers, lines, and error bars in ``[0, 1]``.
        label : str or None, optional
            Legend label for the plotted dataset.
        zorder : int or None, optional
            Drawing order relative to other artists.
        **extra_kwargs : Any
            Additional styling keyword arguments forwarded to line/marker
            rendering.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> temp_k = np.array([280.0, 300.0, 320.0, 340.0, 360.0, 380.0])
        >>> rate = np.array([0.42, 0.78, 1.35, 2.24, 3.60, 5.45])
        >>> sigma = np.array([0.06, 0.09, 0.14, 0.21, 0.28, 0.36])
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
        >>> ax.errorbar(temp_k, rate, yerr=sigma, fmt="o-", color="#0f766e", capsize=3.5, label="Measured")
        >>> ax.format(xlabel="Temperature ($T$, K)", ylabel="Reaction rate ($k$, s$^{-1}$)")
        >>> ax.legend(loc="ul")
        >>> fig.save("errorbar_reaction_rate.svg")
        """
        gx, gy = extract_xy(data=data, x=x, y=y)
        if gx is None or gy is None:
            raise ValueError("errorbar() requires x and y")
        if data is not None and isinstance(xerr, str):
            xerr = extract_1d_values(data=data, key_or_values=xerr)
        if data is not None and isinstance(yerr, str):
            yerr = extract_1d_values(data=data, key_or_values=yerr)

        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        def _split_err(
            err: Any, n_pts: int
        ) -> tuple[np.ndarray | None, np.ndarray | None]:
            """Return ``(err_high, err_low)`` preserving exact data coordinates."""
            if err is None:
                return None, None
            arr = np.asarray(err, dtype=np.float64)
            if arr.ndim == 0:
                return np.full(n_pts, float(arr), dtype=np.float64), None
            if arr.ndim == 2 and arr.shape[0] == 2:
                lo = arr[0].ravel()
                hi = arr[1].ravel()
                if np.array_equal(lo, hi):
                    return hi, None
                return hi, lo
            if arr.ndim == 1 and arr.size == 2 and n_pts == 1:
                lo = np.asarray([arr[0]], dtype=np.float64)
                hi = np.asarray([arr[1]], dtype=np.float64)
                if np.array_equal(lo, hi):
                    return hi, None
                return hi, lo
            return arr.ravel(), None

        eff_xerr_hi, eff_xerr_lo = _split_err(xerr, x_num.size)
        eff_yerr_hi, eff_yerr_lo = _split_err(yerr, y_num.size)

        fmt_str = str(fmt).strip() if fmt is not None else ""
        fmt_is_none = fmt_str.lower() == "none"
        fmt_col, fmt_mk, fmt_ls = (
            _parse_mpl_fmt(fmt_str)
            if (fmt_str and not fmt_is_none)
            else (None, None, None)
        )

        eff_eb_lw = linewidth if linewidth is not None else lw
        if eff_eb_lw is not None:
            eff_eb_lw = float(np.asarray(eff_eb_lw).ravel()[0])
        eff_eb_ms = markersize if markersize is not None else ms
        if eff_eb_ms is not None:
            eff_eb_ms = float(np.asarray(eff_eb_ms).ravel()[0])
        eff_eb_alpha = 1.0 if alpha is None else float(np.asarray(alpha).ravel()[0])
        eff_capsize = float(np.asarray(capsize).ravel()[0])
        eff_elinewidth = float(elinewidth) if elinewidth is not None else None
        eff_capthick = float(capthick) if capthick is not None else None

        if fmt_is_none:
            eff_ls_str, eff_dash_pattern, eff_dash_offset = "none", None, None
            eff_mk: str | None = "none"
        else:
            raw_ls = linestyle if linestyle is not None else ls
            if raw_ls is None:
                if fmt_str:
                    raw_ls = fmt_ls if fmt_ls is not None else "none"
                else:
                    raw_ls = "-"
            eff_ls_str, eff_dash_pattern, eff_dash_offset = (
                _normalize_linestyle_and_dashes(
                    raw_ls, dashes=extra_kwargs.get("dashes")
                )
            )

            eff_mk = marker
            if eff_mk is None:
                if fmt_str:
                    eff_mk = fmt_mk if fmt_mk is not None else "none"
                else:
                    eff_mk = "o"

        eff_data_color = _coerce_single_color(
            color if color is not None else (c if c is not None else fmt_col)
        )
        eff_ecolor = _coerce_single_color(ecolor) if ecolor is not None else None
        eff_mfc = _coerce_single_color(
            markerfacecolor if markerfacecolor is not None else mfc
        )
        eff_mec = _coerce_single_color(
            markeredgecolor if markeredgecolor is not None else mec
        )
        eff_mew = (
            float(markeredgewidth)
            if markeredgewidth is not None
            else (float(mew) if mew is not None else None)
        )

        has_line = not (
            isinstance(eff_ls_str, str)
            and eff_ls_str.strip().lower() in ("none", "", " ")
            and eff_dash_pattern is None
        )
        has_marker = not (
            isinstance(eff_mk, str) and eff_mk.strip().lower() in ("none", "", " ")
        )

        def _err_arg(arr: np.ndarray | None) -> Any:
            if arr is None:
                return None
            return float(arr.ravel()[0]) if arr.size == 1 else arr

        xerr_hi_arg = _err_arg(eff_xerr_hi)
        xerr_lo_arg = _err_arg(eff_xerr_lo)
        yerr_hi_arg = _err_arg(eff_yerr_hi)
        yerr_lo_arg = _err_arg(eff_yerr_lo)

        use_simple_errorbar = (
            eff_mfc is None
            and eff_mec is None
            and eff_mew is None
            and has_line
            and eff_ls_str in ("-", "solid")
            and eff_dash_pattern is None
        )

        if use_simple_errorbar:
            self._handle.add_errorbar(
                self._id,
                x_num,
                y_num,
                xerr=xerr_hi_arg,
                yerr=yerr_hi_arg,
                xerr_low=xerr_lo_arg,
                yerr_low=yerr_lo_arg,
                color=eff_data_color,
                ecolor=eff_ecolor,
                elinewidth=eff_elinewidth,
                capthick=eff_capthick,
                linewidth=eff_eb_lw,
                capsize=eff_capsize,
                marker=eff_mk,
                markersize=eff_eb_ms,
                alpha=eff_eb_alpha,
                label=label,
                zorder=zorder,
            )
            eff_handle_col = eff_data_color
        else:
            if eff_data_color is None:
                eff_data_color = self._handle.next_cycle_color(self._id)
            bar_color = eff_ecolor if eff_ecolor is not None else eff_data_color
            eff_handle_col = eff_data_color if (has_line or has_marker) else bar_color
            eb_label = label if not (has_line or has_marker) else None

            # Draw native error bars + caps with linewidth=0.0 so Rust suppresses any solid connecting line
            self._handle.add_errorbar(
                self._id,
                x_num,
                y_num,
                xerr=xerr_hi_arg,
                yerr=yerr_hi_arg,
                xerr_low=xerr_lo_arg,
                yerr_low=yerr_lo_arg,
                color=bar_color,
                ecolor=bar_color,
                elinewidth=eff_elinewidth,
                capthick=eff_capthick,
                linewidth=0.0,
                capsize=eff_capsize,
                marker="none",
                markersize=0.0,
                alpha=eff_eb_alpha,
                label=eb_label,
                zorder=zorder,
            )

            # Draw data connecting line and/or markers at exact unmodified (x_num, y_num)
            if has_line or has_marker:
                self._handle.add_line(
                    self._id,
                    x_num,
                    y_num,
                    label=label,
                    color=eff_data_color,
                    linewidth=eff_eb_lw,
                    linestyle=eff_ls_str if has_line else "none",
                    marker=eff_mk if has_marker else "none",
                    markersize=eff_eb_ms,
                    markerfacecolor=eff_mfc,
                    markeredgecolor=eff_mec,
                    markeredgewidth=eff_mew,
                    dash_pattern=eff_dash_pattern if has_line else None,
                    dash_offset=eff_dash_offset if has_line else None,
                    alpha=eff_eb_alpha,
                    zorder=zorder,
                )

        eb_handle = _ArtistHandle(
            self,
            kind="line",
            label=label,
            color=eff_handle_col,
            linewidth=eff_eb_lw,
            linestyle=eff_ls_str if has_line else "none",
            marker=eff_mk if has_marker else "none",
            markersize=eff_eb_ms,
            markerfacecolor=eff_mfc,
            markeredgecolor=eff_mec,
            markeredgewidth=eff_mew,
            alpha=eff_eb_alpha,
        )
        self.lines.append(eb_handle)
        return self

    def stem(
        self,
        *args: Any,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        bottom: float = 0.0,
        baseline: float | None = None,
        linefmt: str | None = None,
        markerfmt: str | None = None,
        line_color: str | None = None,
        marker_color: str | None = None,
        color: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Axes:
        r"""Draw a vertical discrete stem plot connecting sample heads to a baseline.

        Draws vertical stems from ``bottom`` (or ``baseline``) to each ``(x, y)``
        point with head markers and a horizontal reference baseline.

        Parameters
        ----------
        *args : Any
            Positional ``(y,)`` or ``(x, y)`` numeric arrays (or supply
            ``data``, ``x``, and ``y`` keywords).
        data : DataFrame or mapping of str to array-like, optional
            Tabular container resolving ``x`` and ``y`` column names.
        x : 1D array-like, str, or None, optional
            Horizontal stem positions (or column name in ``data``).
        y : 1D array-like, str, or None, optional
            Vertical stem heights (or column name in ``data``).
        bottom : float, default 0.0
            Y-coordinate of the horizontal reference baseline.
        baseline : float or None, optional
            Alias overriding ``bottom`` when specified.
        linefmt : str or None, optional
            Matplotlib-style format string for stem lines (e.g. ``'C0-'``).
        markerfmt : str or None, optional
            Matplotlib-style format string for stem head markers (e.g. ``'C0o'``).
        line_color : str or None, optional
            Explicit stem stroke color.
        marker_color : str or None, optional
            Explicit stem head marker color.
        color : str or None, optional
            Shared fallback color for both stems and head markers.
        linewidth : float or None, optional
            Stem stroke width in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        markersize : float or None, optional
            Head marker diameter in points.
        ms : float or None, optional
            Short alias for ``markersize`` in points.
        alpha : float, default 1.0
            Opacity of stems and markers in ``[0, 1]``.
        label : str or None, optional
            Legend label for the stem series.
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
        >>> k = np.arange(0, 16)
        >>> impulse = np.exp(-0.22 * k) * np.cos(0.75 * k)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.stem(k, impulse, bottom=0.0, color="#1d4ed8", label="FIR taps")
        >>> ax.format(xlabel="Sample index ($n$)", ylabel="Impulse response ($h[n]$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("stem_fir_impulse.svg")
        """
        if len(args) == 1:
            y = args[0]
        elif len(args) == 2:
            x, y = args[0], args[1]
        elif len(args) > 2:
            raise TypeError(
                f"stem() expected at most 2 positional arguments, got {len(args)}"
            )

        gx, gy = extract_xy(data=data, x=x, y=y)
        if gy is None:
            raise ValueError("stem() requires y data")
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        lfmt_col = _parse_mpl_fmt(linefmt)[0] if linefmt else None
        mfmt_col = _parse_mpl_fmt(markerfmt)[0] if markerfmt else None
        lc = (
            line_color
            if line_color is not None
            else (color if color is not None else lfmt_col)
        )
        mc = marker_color if marker_color is not None else mfmt_col
        base_val = float(baseline) if baseline is not None else float(bottom)

        self._handle.add_stem(
            self._id,
            x_num,
            y_num,
            baseline=base_val,
            line_color=lc,
            marker_color=mc,
            linewidth=linewidth if linewidth is not None else lw,
            markersize=markersize if markersize is not None else ms,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        return self

    def stemx(
        self,
        y: Any,
        x: Any = None,
        *,
        bottom: float = 0.0,
        baseline: float | None = None,
        color: str | None = None,
        line_color: str | None = None,
        linecolor: str | None = None,
        marker_color: str | None = None,
        marker: str = "o",
        linewidth: float | None = None,
        lw: float | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        r"""Draw horizontal discrete stems connecting sample heads to a vertical baseline.

        Horizontal counterpart to :meth:`stem`, rendering stems from
        ``x = bottom`` to ``(x, y)`` using horizontal line segments and markers.

        Parameters
        ----------
        y : 1D array-like
            Vertical stem positions along the y-axis (or horizontal stem values
            when ``x`` is ``None``).
        x : 1D array-like or None, optional
            Horizontal stem endpoints matching ``y``.
        bottom : float, default 0.0
            X-coordinate of the vertical reference baseline.
        baseline : float or None, optional
            Alias overriding ``bottom`` when provided.
        color : str or None, optional
            Shared fallback color for stems and head markers.
        line_color : str or None, optional
            Explicit stem stroke color.
        linecolor : str or None, optional
            Alias for ``line_color``.
        marker_color : str or None, optional
            Explicit head marker fill color.
        marker : str, default 'o'
            Marker symbol drawn at each stem head.
        linewidth : float or None, optional
            Stem stroke width in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        markersize : float or None, optional
            Head marker diameter in points.
        ms : float or None, optional
            Short alias for ``markersize`` in points.
        alpha : float, default 1.0
            Opacity of stems and markers in ``[0, 1]``.
        label : str or None, optional
            Legend label for the horizontal stem series.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> lag = np.arange(1, 11, dtype=float)
        >>> pacf = np.array([0.82, -0.34, 0.19, -0.11, 0.06, -0.04, 0.03, -0.02, 0.01, -0.01])
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.8)
        >>> ax.stemx(lag, pacf, bottom=0.0, color="#0f766e", label="PACF")
        >>> ax.format(xlabel="Partial autocorrelation ($\\phi_{kk}$)", ylabel="Lag ($k$)")
        >>> fig.save("stemx_pacf.svg")
        """
        if x is None:
            x_arr = np.asarray(y, dtype=np.float64).ravel()
            y_arr = np.arange(x_arr.size, dtype=np.float64)
        else:
            y_arr = np.asarray(y, dtype=np.float64).ravel()
            x_arr = np.asarray(x, dtype=np.float64).ravel()
        if x_arr.size != y_arr.size:
            raise ValueError(
                f"stemx() y length ({y_arr.size}) != x length ({x_arr.size})"
            )
        if y_arr.size == 0:
            return self
        base_val = float(baseline) if baseline is not None else float(bottom)
        lc = (
            line_color
            if line_color is not None
            else (linecolor if linecolor is not None else color)
        )
        mc = marker_color if marker_color is not None else color
        lw_val = float(
            linewidth
            if linewidth is not None
            else (lw if lw is not None else rc["linewidth"])
        )
        ms_val = float(
            markersize if markersize is not None else (ms if ms is not None else 5.0)
        )
        self.hlines(y_arr, base_val, x_arr, color=lc, lw=lw_val, alpha=float(alpha))
        self.scatter(
            x_arr,
            y_arr,
            s=ms_val**2,
            color=mc,
            marker=marker,
            alpha=float(alpha),
            label=label,
        )
        return self

    def axhline(
        self,
        y: Any = 0.0,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        r"""Add a horizontal reference line across the axes at ``y``.

        Draws a straight horizontal guide spanning normalized axes x-fraction
        ``[xmin, xmax]`` at data coordinate ``y``.

        Parameters
        ----------
        y : float or datetime-like, default 0.0
            Vertical data coordinate at which to place the horizontal line.
        xmin : float, default 0.0
            Left endpoint in normalized axes coordinates ``[0, 1]``.
        xmax : float, default 1.0
            Right endpoint in normalized axes coordinates ``[0, 1]``.
        color : str or None, optional
            Line stroke color string.
        c : str or None, optional
            Short alias for ``color``.
        linewidth : float or None, optional
            Line stroke width in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        linestyle : str or None, optional
            Line dash pattern (e.g. ``'--'``, ``':'``, ``'-.'``).
        ls : str or None, optional
            Short alias for ``linestyle``.
        alpha : float, default 1.0
            Line opacity in ``[0, 1]``.
        label : str or None, optional
            Legend label for the reference line.
        zorder : float or None, optional
            Drawing order relative to other artists.
        clip_on : bool or None, optional
            Optional clipping flag for Matplotlib API compatibility.
        **extra_kwargs : Any
            Additional line styling keyword arguments.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 100)
        >>> y = 1.0 - np.exp(-0.5 * x) * np.cos(2.0 * x)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.plot(x, y, color="#1d4ed8", linewidth=1.8, label="Step response")
        >>> ax.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Steady state")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Output ($y$)")
        >>> ax.legend(loc="lr")
        >>> fig.save("axhline_step_response.svg")
        """
        if _mp_data.is_datetime_scalar(y):
            self._is_datetime_y = True
        eff_col = color if color is not None else c
        eff_lw = linewidth if linewidth is not None else lw
        eff_ls = linestyle if linestyle is not None else ls
        self._handle.add_hline(
            self._id,
            _mp_data.coerce_coord_scalar(y),
            xmin_frac=float(xmin),
            xmax_frac=float(xmax),
            color=eff_col,
            linewidth=eff_lw,
            linestyle=eff_ls,
            alpha=float(alpha),
            label=label,
            zorder=int(round(zorder)) if zorder is not None else None,
        )
        self.lines.append(
            _ArtistHandle(
                self,
                kind="line",
                label=label,
                color=eff_col,
                linewidth=eff_lw,
                linestyle=eff_ls,
                alpha=float(alpha),
            )
        )
        return self

    def axvline(
        self,
        x: Any = 0.0,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: float | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: Any,
    ) -> Axes:
        r"""Add a vertical reference line across the axes at ``x``.

        Draws a straight vertical guide spanning normalized axes y-fraction
        ``[ymin, ymax]`` at data coordinate ``x``.

        Parameters
        ----------
        x : float or datetime-like, default 0.0
            Horizontal data coordinate at which to place the vertical line.
        ymin : float, default 0.0
            Bottom endpoint in normalized axes coordinates ``[0, 1]``.
        ymax : float, default 1.0
            Top endpoint in normalized axes coordinates ``[0, 1]``.
        color : str or None, optional
            Line stroke color string.
        c : str or None, optional
            Short alias for ``color``.
        linewidth : float or None, optional
            Line stroke width in points.
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        linestyle : str or None, optional
            Line dash pattern (e.g. ``'--'``, ``':'``, ``'-.'``).
        ls : str or None, optional
            Short alias for ``linestyle``.
        alpha : float, default 1.0
            Line opacity in ``[0, 1]``.
        label : str or None, optional
            Legend label for the vertical reference line.
        zorder : float or None, optional
            Drawing order relative to other artists.
        clip_on : bool or None, optional
            Optional clipping flag for Matplotlib API compatibility.
        **extra_kwargs : Any
            Additional line styling keyword arguments.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> wl = np.linspace(380.0, 740.0, 180)
        >>> spec = np.exp(-0.5 * ((wl - 532.0) / 18.0) ** 2)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.plot(wl, spec, color="#0f766e", linewidth=1.8, label="Emission")
        >>> ax.axvline(532.0, color="#dc2626", linestyle="--", linewidth=1.2, label="532 nm peak")
        >>> ax.format(xlabel="Wavelength ($\\lambda$, nm)", ylabel="Intensity ($I$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("axvline_emission_peak.svg")
        """
        if _mp_data.is_datetime_scalar(x):
            self._is_datetime_x = True
        eff_col = color if color is not None else c
        eff_lw = linewidth if linewidth is not None else lw
        eff_ls = linestyle if linestyle is not None else ls
        self._handle.add_vline(
            self._id,
            _mp_data.coerce_coord_scalar(x),
            ymin_frac=float(ymin),
            ymax_frac=float(ymax),
            color=eff_col,
            linewidth=eff_lw,
            linestyle=eff_ls,
            alpha=float(alpha),
            label=label,
            zorder=int(round(zorder)) if zorder is not None else None,
        )
        self.lines.append(
            _ArtistHandle(
                self,
                kind="line",
                label=label,
                color=eff_col,
                linewidth=eff_lw,
                linestyle=eff_ls,
                alpha=float(alpha),
            )
        )
        return self

    def parametric(
        self,
        x: Any,
        y: Any = None,
        c: Any = None,
        *,
        color: Any = None,
        values: Any = None,
        labels: Any = None,
        legend: Any = None,
        legend_kw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Mappable:
        r"""Plot a color-graded parametric polyline colored by ``c``, ``values``, or ``color``.

        Delegates to :func:`plotato.plot_types.parametric` and returns a
        :class:`~plotato.axes.Mappable` that supports continuous or discrete
        colorbars and optional legends.

        Parameters
        ----------
        x : 1D array-like
            X-coordinates of length ``N`` (or y-coordinates when ``y`` is
            ``None``).
        y : 1D array-like or None, optional
            Y-coordinates matching the length of ``x`` along the parametric curve.
        c : 1D array-like of float or str, optional
            Per-vertex (length ``N``) or per-segment (length ``N - 1``) scalar
            or categorical coloring variable (defaults to normalized arc length).
        color : 1D array-like or str or None, optional
            Alternative coloring array or explicit color override when ``c`` is
            omitted.
        values : 1D array-like or None, optional
            UltraPlot-style alias for ``c`` supplying scalar parameter values.
        labels : sequence of str or None, optional
            Categorical tick labels corresponding to discrete segments along
            the parametric trajectory.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'ur'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **kwargs : Any
            Additional keyword arguments forwarded to
            :func:`plotato.plot_types.parametric`, such as ``cmap``, ``vmin``,
            ``vmax``, ``norm``, ``levels``, ``linewidth``, ``alpha``, and
            ``colorbar``.

        Returns
        -------
        Mappable
            Color-mapping handle for the parametric curve.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 2.0 * np.pi, 200)
        >>> x = np.sin(2.0 * t)
        >>> y = np.sin(3.0 * t)
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> m = ax.parametric(x, y, c=t, cmap="plasma", linewidth=2.4, colorbar="r",
        ...                   colorbar_kw={"label": "Phase ($\\theta$, rad)"})
        >>> ax.format(xlabel="Oscillator X ($x$)", ylabel="Oscillator Y ($y$)", aspect="equal")
        >>> fig.save("ax_parametric_lissajous.svg")
        """
        if labels is not None and "label" not in kwargs:
            kwargs["label"] = labels if isinstance(labels, str) else str(labels)
        eff_c = c if c is not None else values
        if color is not None:
            # Handle single color string, single RGB(A) tuple, or list of colors
            if isinstance(color, str):
                kwargs.setdefault("cmap", Colormap([color, color]))
            elif (
                isinstance(color, (tuple, list))
                and len(color) in (3, 4)
                and all(isinstance(v, (int, float, np.number)) for v in color)
            ):
                hx = rgba_to_hex(
                    tuple(float(v) for v in color), include_alpha=(len(color) == 4)
                )
                kwargs.setdefault("cmap", Colormap([hx, hx]))
            elif isinstance(color, (list, tuple, np.ndarray)) and len(color) > 0:
                col_list: list[str] = []
                for item in color:
                    if isinstance(item, str):
                        col_list.append(item)
                    elif isinstance(item, (tuple, list, np.ndarray)) and len(item) in (
                        3,
                        4,
                    ):
                        col_list.append(
                            rgba_to_hex(
                                tuple(float(v) for v in item),
                                include_alpha=(len(item) == 4),
                            )
                        )
                if col_list:
                    kwargs.setdefault("cmap", Colormap(col_list))
                    if eff_c is None:
                        n_pts = len(np.asarray(x).ravel())
                        eff_c = np.linspace(0.0, 1.0, n_pts)
        mappable = _plot_types.parametric(self, x, y, c=eff_c, **kwargs)
        if legend is not None and legend is not False:
            self._maybe_add_guides(mappable, legend=legend, legend_kw=legend_kw)
        return mappable

    def step(
        self, x: Any, y: Any = None, where: StepWhere = "pre", **kwargs: Any
    ) -> Axes:
        r"""Plot a piecewise-constant vertical step curve.

        Convenience method delegating to :func:`plotato.extra_plots.step`.

        Parameters
        ----------
        x : 1D array-like
            Monotonic x-coordinates (or y-values when ``y`` is omitted).
        y : 1D array-like or None, optional
            Step heights at each x-coordinate matching the length of ``x``.
        where : {'pre', 'mid', 'post'}, default 'pre'
            Placement of vertical step transitions relative to ``x``.
        **kwargs : Any
            Line styling forwarded to :meth:`plot` (such as ``color``,
            ``linewidth``, ``linestyle``, ``alpha``, ``label``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.arange(0, 10, dtype=float)
        >>> state = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 1.5, 3.0, 3.0, 2.5, 2.5])
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.step(t, state, where="post", color="#0f766e", linewidth=2.0, label="Queue depth")
        >>> ax.format(xlabel="Step ($k$)", ylabel="Active jobs ($N$)")
        >>> ax.legend(loc="ul")
        >>> fig.save("ax_step_queue.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.step(self, x, y=y, where=where, **kwargs)

    def stepx(self, y: Any, x: Any = None, where: str = "pre", **kwargs: Any) -> Axes:
        r"""Plot an axis-swapped piecewise-constant step curve along ``y``.

        Convenience method delegating to :func:`plotato.extra_plots.stepx`.

        Parameters
        ----------
        y : 1D array-like
            Vertical coordinate values along the y-axis (or x-values when ``x``
            is omitted).
        x : 1D array-like or None, optional
            Horizontal step values corresponding to each coordinate in ``y``.
        where : {'pre', 'mid', 'post'}, default 'pre'
            Placement of horizontal step transitions relative to ``y``.
        **kwargs : Any
            Line styling keyword arguments forwarded to :meth:`plot`.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> layer_km = np.linspace(0.0, 40.0, 9)
        >>> vp = np.array([5.4, 5.8, 6.2, 6.5, 6.8, 7.9, 8.0, 8.1, 8.2])
        >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.6)
        >>> ax.stepx(layer_km, vp, where="post", color="#1d4ed8", linewidth=2.0)
        >>> ax.format(xlabel="P-wave speed ($v_p$, km/s)", ylabel="Depth ($z$, km)", yreverse=True)
        >>> fig.save("ax_stepx_velocity.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.stepx(self, y, x=x, where=where, **kwargs)

    def hlines(self, y: Any, xmin: Any, xmax: Any, **kwargs: Any) -> Axes:
        r"""Draw horizontal line segments at each ``y`` from ``xmin`` to ``xmax``.

        Convenience method delegating to :func:`plotato.extra_plots.hlines`.

        Parameters
        ----------
        y : float or 1D array-like
            Vertical coordinate(s) for each horizontal line segment.
        xmin : float or 1D array-like
            Left x-endpoint(s) broadcastable with ``y``.
        xmax : float or 1D array-like
            Right x-endpoint(s) broadcastable with ``y``.
        **kwargs : Any
            Styling options forwarded to :func:`plotato.extra_plots.hlines`
            (such as ``colors``, ``linestyles``, ``linewidth``, ``alpha``,
            ``negpos``, ``label``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> y = np.arange(4, dtype=float)
        >>> lo = np.array([0.5, 1.2, 0.9, 1.8])
        >>> hi = np.array([2.4, 3.1, 2.7, 3.9])
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.6)
        >>> ax.hlines(y, lo, hi, colors="#0f766e", linewidth=2.2, label="Interval")
        >>> ax.format(xlabel="Duration ($t$, s)", ylabel="Stage ($k$)")
        >>> fig.save("ax_hlines_intervals.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.hlines(self, y, xmin, xmax, **kwargs)

    def vlines(self, x: Any, ymin: Any, ymax: Any, **kwargs: Any) -> Axes:
        r"""Draw vertical line segments at each ``x`` from ``ymin`` to ``ymax``.

        Convenience method delegating to :func:`plotato.extra_plots.vlines`.

        Parameters
        ----------
        x : float or 1D array-like
            Horizontal coordinate(s) for each vertical line segment.
        ymin : float or 1D array-like
            Bottom y-endpoint(s) broadcastable with ``x``.
        ymax : float or 1D array-like
            Top y-endpoint(s) broadcastable with ``x``.
        **kwargs : Any
            Styling options forwarded to :func:`plotato.extra_plots.vlines`
            (such as ``colors``, ``linestyles``, ``linewidth``, ``alpha``,
            ``negpos``, ``label``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.array([2.0, 4.5, 7.0, 9.5, 12.0])
        >>> hi = np.array([0.45, 0.92, 0.68, 1.0, 0.54])
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.vlines(x, 0.0, hi, colors="#1d4ed8", linewidth=2.0)
        >>> ax.format(xlabel="Retention time ($t_R$, min)", ylabel="Peak height ($H$)")
        >>> fig.save("ax_vlines_peaks.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.vlines(self, x, ymin, ymax, **kwargs)

    def lollipop(self, x: Any, y: Any = None, **kwargs: Any) -> Axes:
        r"""Draw a vertical lollipop chart with stems from baseline and head markers.

        Convenience method delegating to :func:`plotato.extra_plots.lollipop`.

        Parameters
        ----------
        x : array-like, 2D array, mapping, or DataFrame
            Category positions/labels, or stem values directly when ``y`` is
            ``None``.
        y : array-like, 2D array, mapping, or DataFrame, optional
            Stem heights corresponding to ``x`` (supports 1D or grouped 2D
            inputs).
        **kwargs : Any
            Styling options forwarded to :func:`plotato.extra_plots.lollipop`
            (such as ``baseline``, ``color``, ``linecolor``, ``marker``,
            ``markersize``, ``linewidth``, ``width``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> metrics = ["R2", "MAE", "RMSE", "Bias", "Skill"]
        >>> vals = np.array([0.89, 0.72, 0.78, 0.65, 0.84])
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.lollipop(metrics, vals, color="#0f766e", markersize=7.0)
        >>> ax.format(ylabel="Normalized score ($S$)", title="Validation Summary")
        >>> fig.save("ax_lollipop_metrics.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.lollipop(self, x, y=y, **kwargs)

    def lollipoph(self, y: Any, x: Any = None, **kwargs: Any) -> Axes:
        r"""Draw a horizontal lollipop chart with stems extending along the x-axis.

        Convenience method delegating to :func:`plotato.extra_plots.lollipoph`.

        Parameters
        ----------
        y : array-like, 2D array, mapping, or DataFrame
            Vertical category positions/labels, or stem values when ``x`` is
            ``None``.
        x : array-like, 2D array, mapping, or DataFrame, optional
            Horizontal stem lengths corresponding to ``y``.
        **kwargs : Any
            Styling options forwarded to :func:`plotato.extra_plots.lollipoph`
            (such as ``baseline``, ``color``, ``linecolor``, ``marker``,
            ``markersize``, ``linewidth``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> pathways = ["Glycolysis", "TCA", "OxPhos", "PPP", "Lipids"]
        >>> nes = np.array([2.1, -1.6, 2.7, 1.3, -1.9])
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.lollipoph(pathways, nes, baseline=0.0, color="#1d4ed8", markersize=7.0)
        >>> ax.format(xlabel="Normalized enrichment ($\\mathrm{NES}$)")
        >>> fig.save("ax_lollipoph_pathways.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.lollipoph(self, y, x=x, **kwargs)

    def stairs(self, values: Any, edges: Any = None, **kwargs: Any) -> Axes:
        r"""Draw a stepwise-constant staircase plot from bin values and edges.

        Convenience method delegating to :func:`plotato.extra_plots.stairs`.

        Parameters
        ----------
        values : 1D array-like
            Bin heights of length ``N`` for each interval.
        edges : 1D array-like or None, optional
            Monotonic bin edges of length ``N + 1`` (defaults to ``0..N``).
        **kwargs : Any
            Styling options forwarded to :func:`plotato.extra_plots.stairs`,
            including ``orientation``, ``baseline``, ``fill``, ``color``,
            ``linewidth``, ``alpha``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(3)
        >>> counts, edges = np.histogram(rng.normal(5.0, 1.4, size=500), bins=16)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.stairs(counts, edges, fill=True, color="#1d4ed8", alpha=0.32)
        >>> ax.format(xlabel="Energy ($E$, MeV)", ylabel="Counts ($N$)")
        >>> fig.save("ax_stairs_counts.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.stairs(self, values, edges, **kwargs)

    def eventplot(self, positions: Any, **kwargs: Any) -> Axes:
        r"""Draw identical parallel tick lines at specified event positions.

        Convenience method delegating to :func:`plotato.extra_plots.eventplot`.

        Parameters
        ----------
        positions : 1D array-like or sequence of 1D array-like
            Event timestamps/coordinates for a single series or a sequence of
            parallel series (e.g. spike trains).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.eventplot`,
            including ``orientation``, ``lineoffsets``, ``linelengths``,
            ``linewidths``, ``colors``, ``linestyles``, ``alpha``, and
            ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(11)
        >>> trains = [np.sort(rng.uniform(0.0, 5.0, size=18)) for _ in range(3)]
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.4)
        >>> ax.eventplot(trains, lineoffsets=[1.0, 2.0, 3.0], linelengths=0.65)
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Trial ($k$)")
        >>> fig.save("ax_eventplot_trials.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.eventplot(self, positions, **kwargs)

    def axline(self, xy1: Any, xy2: Any = None, **kwargs: Any) -> Axes:
        r"""Draw an infinitely extended straight line through ``xy1`` and ``xy2`` or with ``slope``.

        Convenience method delegating to :func:`plotato.extra_plots.axline`.

        Parameters
        ----------
        xy1 : sequence of 2 float
            First anchor point ``(x1, y1)`` in data coordinates.
        xy2 : sequence of 2 float or None, optional
            Second point ``(x2, y2)`` defining the line direction (mutually
            exclusive with ``slope``).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.axline`, including
            ``slope``, ``color``, ``linewidth``, ``linestyle``, ``alpha``, and
            ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 30)
        >>> y = 2.1 * x + 0.5
        >>> fig, ax = plt.subplots(refwidth=4.0, refheight=3.0)
        >>> ax.scatter(x, y, s=26.0, color="#0f766e", label="Samples")
        >>> ax.axline((0.0, 0.5), slope=2.1, linestyle="--", color="#dc2626", label="Fit")
        >>> ax.format(xlabel="Input ($x$)", ylabel="Response ($y$)")
        >>> ax.legend(loc="ul")
        >>> fig.save("ax_axline_fit.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.axline(self, xy1, xy2=xy2, **kwargs)

    def arrow(self, x: float, y: float, dx: float, dy: float, **kwargs: Any) -> Axes:
        r"""Draw a vector arrow from ``(x, y)`` to ``(x + dx, y + dy)``.

        Convenience method delegating to :func:`plotato.extra_plots.arrow`.

        Parameters
        ----------
        x : float
            Arrow tail x-coordinate in data units.
        y : float
            Arrow tail y-coordinate in data units.
        dx : float
            Horizontal displacement from tail to tip.
        dy : float
            Vertical displacement from tail to tip.
        **kwargs : Any
            Styling options forwarded to :func:`plotato.extra_plots.arrow`,
            including ``color``, ``width``, ``head_width``, ``head_length``,
            ``alpha``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
        >>> ax.arrow(0.0, 0.0, 1.5, 0.9, color="#0f766e", width=2.0, label="v1")
        >>> ax.arrow(1.5, 0.9, -0.6, 1.2, color="#d97706", width=2.0, label="v2")
        >>> ax.format(xlim=(-0.5, 2.2), ylim=(-0.4, 2.5), xlabel="East ($x$)", ylabel="North ($y$)")
        >>> ax.legend(loc="ul")
        >>> fig.save("ax_arrow_vectors.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.arrow(self, x, y, dx, dy, **kwargs)

    def table(self, cellText: Any = None, **kwargs: Any) -> Axes:
        r"""Render a clean tabular summary grid on this axes or in an attached panel.

        Convenience method delegating to :func:`plotato.extra_plots.table`.

        Parameters
        ----------
        cellText : sequence of sequence of Any or None, optional
            2D row-major matrix of cell values rendered as strings inside the
            table grid.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.table`, including
            ``rowLabels``, ``colLabels``, ``cellColours``, ``loc``, and
            ``fontsize``.

        Returns
        -------
        Axes
            The axes (or attached panel axes) containing the rendered table.

        Examples
        --------
        >>> import plotato as plt
        >>> cells = [["0.92", "8.4 ms"], ["0.95", "19.2 ms"]]
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.0)
        >>> ax.table(cellText=cells, rowLabels=["Small", "Large"], colLabels=["F1", "Time"], loc="center")
        >>> ax.format(title="Evaluation Table")
        >>> fig.save("ax_table_eval.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.table(self, cellText=cellText, **kwargs)

    def specgram(self, x: Any, **kwargs: Any) -> Mappable:
        r"""Compute and plot a short-time Fourier transform (STFT) spectrogram of ``x``.

        Convenience method delegating to :func:`plotato.extra_plots.specgram`.

        Parameters
        ----------
        x : 1D array-like
            Real-valued 1D time-series samples (flattened internally to float64).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.specgram`,
            including ``NFFT``, ``Fs``, ``noverlap``, ``window``, ``cmap``,
            ``mode``, ``scale``, ``vmin``, ``vmax``, and ``colorbar``.

        Returns
        -------
        Mappable
            Color-mapping handle for the rendered spectrogram mesh.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> fs = 512.0
        >>> t = np.arange(0.0, 2.0, 1.0 / fs)
        >>> sig = np.sin(2.0 * np.pi * (15.0 + 50.0 * t) * t)
        >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.8)
        >>> ax.specgram(sig, NFFT=128, Fs=fs, noverlap=96, cmap="viridis")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Frequency ($f$, Hz)")
        >>> fig.save("ax_specgram_chirp.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.specgram(self, x, **kwargs)

    def psd(self, x: Any, **kwargs: Any) -> Any:
        r"""Plot the Welch power spectral density (dB) of a 1D signal ``x``.

        Convenience method delegating to :func:`plotato.extra_plots.psd`.

        Parameters
        ----------
        x : 1D array-like
            Real-valued 1D time-series samples (flattened internally to float64).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.psd`, including
            ``NFFT``, ``Fs``, ``noverlap``, ``window``, ``scale_by_freq``,
            ``color``, ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(4)
        >>> fs = 256.0
        >>> t = np.arange(0.0, 4.0, 1.0 / fs)
        >>> sig = np.sin(2.0 * np.pi * 22.0 * t) + 0.35 * rng.normal(size=t.size)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.psd(sig, NFFT=256, Fs=fs, noverlap=128, color="#1d4ed8")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="PSD ($S_{xx}$, dB/Hz)")
        >>> fig.save("ax_psd_signal.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.psd(self, x, **kwargs)

    def csd(self, x: Any, y: Any, **kwargs: Any) -> Any:
        r"""Plot the Welch cross-spectral density magnitude (dB) between ``x`` and ``y``.

        Convenience method delegating to :func:`plotato.extra_plots.csd`.

        Parameters
        ----------
        x : 1D array-like
            First real-valued 1D time-series signal (flattened to float64).
        y : 1D array-like
            Second real-valued 1D time-series signal aligned with ``x``.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.csd`, including
            ``NFFT``, ``Fs``, ``noverlap``, ``window``, ``scale_by_freq``,
            ``color``, ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(8)
        >>> fs = 256.0
        >>> t = np.arange(0.0, 4.0, 1.0 / fs)
        >>> base = np.sin(2.0 * np.pi * 28.0 * t)
        >>> x = base + 0.3 * rng.normal(size=t.size)
        >>> y = 0.9 * base + 0.3 * rng.normal(size=t.size)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.csd(x, y, NFFT=256, Fs=fs, noverlap=128, color="#0f766e")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="CSD ($|S_{xy}|$, dB/Hz)")
        >>> fig.save("ax_csd_signals.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.csd(self, x, y, **kwargs)

    def cohere(self, x: Any, y: Any, **kwargs: Any) -> Any:
        r"""Plot the magnitude-squared coherence between two 1D signals ``x`` and ``y``.

        Convenience method delegating to :func:`plotato.extra_plots.cohere`.

        Parameters
        ----------
        x : 1D array-like
            First real-valued 1D time-series signal (flattened to float64).
        y : 1D array-like
            Second real-valued 1D time-series signal aligned with ``x``.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.cohere`, including
            ``NFFT``, ``Fs``, ``noverlap``, ``window``, ``color``,
            ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(9)
        >>> fs = 256.0
        >>> t = np.arange(0.0, 6.0, 1.0 / fs)
        >>> shared = np.sin(2.0 * np.pi * 25.0 * t)
        >>> x = shared + 0.45 * rng.normal(size=t.size)
        >>> y = np.roll(shared, 3) + 0.45 * rng.normal(size=t.size)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.cohere(x, y, NFFT=128, Fs=fs, noverlap=64, color="#7c3aed")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Coherence ($C_{xy}$)")
        >>> fig.save("ax_cohere_signals.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.cohere(self, x, y, **kwargs)

    def acorr(self, x: Any, **kwargs: Any) -> Any:
        r"""Plot the autocorrelation of a 1D signal ``x`` across symmetric lags.

        Convenience method delegating to :func:`plotato.extra_plots.acorr`.

        Parameters
        ----------
        x : 1D array-like
            Real-valued 1D sequence (flattened internally to float64).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.acorr`, including
            ``normed``, ``detrend``, ``usevlines``, ``maxlags``, ``color``,
            ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(14)
        >>> x = np.sin(np.linspace(0.0, 12.0 * np.pi, 180)) + 0.25 * rng.normal(size=180)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.acorr(x, detrend="mean", maxlags=16, color="#0f766e")
        >>> ax.format(xlabel="Lag ($k$)", ylabel="Autocorrelation ($r_k$)")
        >>> fig.save("ax_acorr_signal.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.acorr(self, x, **kwargs)

    def xcorr(self, x: Any, y: Any, **kwargs: Any) -> Any:
        r"""Plot the cross-correlation between two equal-length 1D signals ``x`` and ``y``.

        Convenience method delegating to :func:`plotato.extra_plots.xcorr`.

        Parameters
        ----------
        x : 1D array-like
            First real-valued 1D input sequence (flattened to float64).
        y : 1D array-like
            Second real-valued 1D input sequence matching the length of ``x``.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.xcorr`, including
            ``normed``, ``detrend``, ``usevlines``, ``maxlags``, ``color``,
            ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(16)
        >>> u = rng.normal(size=160)
        >>> v = np.roll(u, 5) + 0.35 * rng.normal(size=160)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.xcorr(u, v, detrend="mean", maxlags=15, color="#dc2626")
        >>> ax.format(xlabel="Lag ($k$)", ylabel="Cross-correlation ($r_{xy}$)")
        >>> fig.save("ax_xcorr_signals.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.xcorr(self, x, y, **kwargs)

    def magnitude_spectrum(self, x: Any, **kwargs: Any) -> Any:
        r"""Plot the FFT amplitude (magnitude) spectrum of a 1D signal ``x``.

        Convenience method delegating to
        :func:`plotato.extra_plots.magnitude_spectrum`.

        Parameters
        ----------
        x : 1D array-like
            Real-valued 1D time-series samples (flattened internally to float64).
        **kwargs : Any
            Options forwarded to
            :func:`plotato.extra_plots.magnitude_spectrum`, including ``Fs``,
            ``window``, ``pad_to``, ``sides``, ``color``, ``linewidth``, and
            ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> fs = 200.0
        >>> t = np.arange(0.0, 2.0, 1.0 / fs)
        >>> wave = np.sin(2.0 * np.pi * 16.0 * t) + 0.5 * np.sin(2.0 * np.pi * 44.0 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.magnitude_spectrum(wave, Fs=fs, color="#2563eb")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Magnitude ($|X(f)|$)")
        >>> fig.save("ax_magnitude_spectrum.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.magnitude_spectrum(self, x, **kwargs)

    def phase_spectrum(self, x: Any, **kwargs: Any) -> Any:
        r"""Plot the unwrapped FFT phase spectrum (radians) of a 1D signal ``x``.

        Convenience method delegating to
        :func:`plotato.extra_plots.phase_spectrum`.

        Parameters
        ----------
        x : 1D array-like
            Real-valued 1D time-series samples (flattened internally to float64).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.phase_spectrum`,
            including ``Fs``, ``window``, ``pad_to``, ``sides``, ``color``,
            ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> fs = 200.0
        >>> t = np.arange(0.0, 1.5, 1.0 / fs)
        >>> pulse = np.exp(-10.0 * (t - 0.4) ** 2) * np.cos(2.0 * np.pi * 20.0 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.phase_spectrum(pulse, Fs=fs, color="#0f766e")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Phase ($\\phi$, rad)")
        >>> fig.save("ax_phase_spectrum.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.phase_spectrum(self, x, **kwargs)

    def angle_spectrum(self, x: Any, **kwargs: Any) -> Any:
        r"""Plot the wrapped FFT phase angle spectrum (radians in ``[-pi, pi]``) of ``x``.

        Convenience method delegating to
        :func:`plotato.extra_plots.angle_spectrum`.

        Parameters
        ----------
        x : 1D array-like
            Real-valued 1D time-series samples (flattened internally to float64).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.angle_spectrum`,
            including ``Fs``, ``window``, ``pad_to``, ``sides``, ``color``,
            ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> fs = 200.0
        >>> t = np.arange(0.0, 1.5, 1.0 / fs)
        >>> pulse = np.exp(-12.0 * (t - 0.3) ** 2) * np.sin(2.0 * np.pi * 24.0 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.angle_spectrum(pulse, Fs=fs, color="#b45309")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Angle ($\\theta$, rad)")
        >>> fig.save("ax_angle_spectrum.svg")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.angle_spectrum(self, x, **kwargs)

    def correlation_to_angle(self, corr: Any) -> float | np.ndarray:
        r"""Convert Pearson correlation coefficient(s) in ``[-1, 1]`` to Taylor polar angle(s).

        Computes ``arccos(clip(corr, -1, 1))`` in radians for placing models on
        a Taylor diagram.

        Parameters
        ----------
        corr : float or array-like
            Scalar correlation coefficient or array of correlation coefficients
            (clipped to ``[-1.0, 1.0]`` before applying ``arccos``).

        Returns
        -------
        float or numpy.ndarray
            Corresponding polar angle(s) in radians in ``[0, pi]`` (returns a
            Python ``float`` for scalar input and ``ndarray`` otherwise).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=2.8)
        >>> r = np.linspace(-0.5, 1.0, 60)
        >>> angles_deg = np.degrees(ax.correlation_to_angle(r))
        >>> ax.plot(r, angles_deg, color="#1d4ed8", linewidth=1.8)
        >>> ax.format(xlabel="Correlation ($r$)", ylabel="Polar angle ($\\theta$, deg)")
        >>> fig.save("ax_correlation_to_angle.svg")
        """
        arr = np.asarray(corr, dtype=np.float64)
        ang = np.arccos(np.clip(arr, -1.0, 1.0))
        if np.isscalar(corr):
            return float(ang.item())
        return ang

    def plot_corr(self, correlation: Any, stddev: Any, **kwargs: Any) -> Axes:
        r"""Plot ``(correlation, stddev)`` curves or markers on a Taylor diagram axes.

        Convenience method delegating to :func:`plotato.plot_types.plot_corr`.

        Parameters
        ----------
        correlation : float or 1D array-like
            Pearson correlation coefficient(s) in ``[-1, 1]`` matching
            ``stddev``.
        stddev : float or 1D array-like
            Standard deviation value(s) defining radial distance from the
            origin.
        **kwargs : Any
            Line and marker styling forwarded to
            :func:`plotato.plot_types.plot_corr` (such as ``color``,
            ``linestyle``, ``linewidth``, ``marker``, ``markersize``,
            ``label``).

        Returns
        -------
        Axes
            Handle returned by :meth:`plot`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> r = np.array([0.75, 0.84, 0.91, 0.96])
        >>> sd = np.array([1.30, 1.15, 1.04, 0.99])
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> ax.plot_corr(r, sd, color="#0f766e", linestyle="--", marker="o", label="Forecast")
        >>> ax.format(xlabel="Standard deviation ($\\sigma_x$)", ylabel="Standard deviation ($\\sigma_y$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("ax_plot_corr_taylor.svg")
        """
        return _plot_types.plot_corr(self, correlation, stddev, **kwargs)

    def scatter_corr(
        self, correlation: Any, stddev: Any, **kwargs: Any
    ) -> Mappable | Axes:
        r"""Scatter ``(correlation, stddev)`` markers on a Taylor diagram axes.

        Convenience method delegating to :func:`plotato.plot_types.scatter_corr`.

        Parameters
        ----------
        correlation : float or 1D array-like
            Pearson correlation coefficient(s) in ``[-1, 1]`` matching
            ``stddev``.
        stddev : float or 1D array-like
            Standard deviation value(s) defining radial distance from the
            origin.
        **kwargs : Any
            Scatter styling and color-mapping arguments forwarded to
            :func:`plotato.plot_types.scatter_corr` (such as ``s``, ``c``,
            ``cmap``, ``vmin``, ``vmax``, ``marker``, ``label``).

        Returns
        -------
        Mappable or _ArtistHandle
            Handle returned by :meth:`scatter`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> r = np.array([0.72, 0.81, 0.89, 0.94])
        >>> sd = np.array([1.32, 1.18, 1.06, 0.97])
        >>> rmse = np.array([0.85, 0.64, 0.45, 0.31])
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> ax.scatter_corr(r, sd, s=55.0, c=rmse, cmap="viridis", colorbar="r")
        >>> ax.format(xlabel="Standard deviation ($\\sigma_x$)", ylabel="Standard deviation ($\\sigma_y$)")
        >>> fig.save("ax_scatter_corr_taylor.svg")
        """
        return _plot_types.scatter_corr(self, correlation, stddev, **kwargs)

    def stream_plot(
        self,
        capacity: int = 4096,
        window: float | None = None,
        *,
        channels: int = 1,
        label: str | None = None,
        labels: Sequence[str | None] | None = None,
        color: Any = None,
        colors: Sequence[Any] | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        alpha: float = 1.0,
        autoscale_y: bool = True,
        y_pad: float = 0.08,
        y_hysteresis: float = 0.2,
        ylim: tuple[float, float] | None = None,
        downsample: str = "minmax",
        max_points: int = 2048,
        auto_refresh: bool = False,
        refresh_hz: float = 60.0,
    ) -> StreamPlot:
        r"""Create a fixed-capacity ring-buffer streaming telemetry plot on this axes.

        Pre-allocates a ring buffer of ``capacity`` samples per channel in Rust
        so high-rate streaming updates run with zero heap reallocation, optional
        hysteresis y-autoscaling, and automatic MinMax or LTTB downsampling.

        Parameters
        ----------
        capacity : int, default 4096
            Fixed ring-buffer capacity (samples per channel). Memory is
            pre-allocated once with zero heap reallocation on steady-state pushes.
        window : float or None, optional
            Sliding x-axis window width in data units (for example seconds).
            Pass ``None`` to show all samples currently retained in the ring buffer.
        channels : int, default 1
            Number of synchronized y channels sharing the x ring buffer.
            Automatically inferred from ``labels`` or ``colors`` if longer.
        label : str or None, optional
            Legend label for a single-channel stream.
        labels : sequence of str or None, optional
            Per-channel legend labels for a multi-channel stream.
        color : str, tuple, or None, optional
            Explicit color string or RGB/RGBA tuple for a single-channel stream
            (defaults to the active property cycle).
        colors : sequence of Any or None, optional
            Per-channel explicit colors for a multi-channel stream.
        linewidth : float or None, optional
            Line width in points (defaults to active theme line width).
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        linestyle : str or None, optional
            Line style specification (for example ``'-'``, ``'--'``, ``':'``).
        ls : str or None, optional
            Short alias for ``linestyle``.
        alpha : float, default 1.0
            Line opacity in ``[0.0, 1.0]``.
        autoscale_y : bool, default True
            Dynamically auto-range the y-axis with padded hysteresis when ``ylim``
            is not fixed.
        y_pad : float, default 0.08
            Fractional padding added above and below visible y bounds.
        y_hysteresis : float, default 0.2
            Hysteresis deadband in ``[0.0, 0.99]`` preventing y-axis jitter on
            small oscillations so unchanged axes skip layout recalculation.
        ylim : tuple of (float, float) or None, optional
            Explicit fixed y-axis limits ``(ymin, ymax)``.
        downsample : {'minmax', 'lttb', 'none'}, default 'minmax'
            Automatic downsampling strategy applied when visible samples exceed
            ``max_points``.
        max_points : int, default 2048
            Vertex budget per channel triggering automatic downsampling.
        auto_refresh : bool, default False
            When ``True`` and a live viewer window is open, rate-limit live
            viewer updates at ``refresh_hz`` directly from ``append`` / ``extend``.
        refresh_hz : float, default 60.0
            Maximum refresh rate in Hz when ``auto_refresh=True``.

        Returns
        -------
        StreamPlot
            Streaming telemetry handle supporting ``append``, ``extend``,
            ``flush``, ``render_rgba``, ``render_png``, ``render_svg``,
            ``frame_delta``, and ``run_loop``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 5.0, 250)
        >>> voltage = np.sin(2.0 * np.pi * 1.4 * t) * np.exp(-0.15 * t)
        >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.6)
        >>> stream = ax.stream_plot(capacity=1024, window=5.0, color="#0f766e", label="Channel 1")
        >>> stream.extend(t, voltage)
        >>> ax.format(xlabel="Elapsed time ($t$, s)", ylabel="Voltage ($V$, mV)")
        >>> fig.save("ax_stream_plot_telemetry.svg")
        """
        from .streaming import StreamPlot

        eff_lw = linewidth if linewidth is not None else lw
        eff_ls = linestyle if linestyle is not None else ls
        if eff_ls is not None:
            eff_ls, _ = _normalize_linestyle_and_dashes(eff_ls)

        norm_labels: list[str | None] | None = None
        if labels is not None:
            norm_labels = [None if lbl is None else str(lbl) for lbl in labels]
        elif label is not None:
            norm_labels = [str(label)]

        norm_colors: list[str | None] | None = None
        if colors is not None:
            norm_colors = [
                None if c is None else _coerce_single_color(c) for c in colors
            ]
        elif color is not None:
            norm_colors = [_coerce_single_color(color)]

        n_channels = max(
            int(channels),
            len(norm_labels) if norm_labels is not None else 0,
            len(norm_colors) if norm_colors is not None else 0,
            1,
        )
        eff_ylim = (float(ylim[0]), float(ylim[1])) if ylim is not None else None

        raw = getattr(self._handle, "_raw", self._handle)
        stream_id = raw.register_stream(
            self._id,
            capacity=int(capacity),
            window=None if window is None else float(window),
            channels=n_channels,
            labels=norm_labels,
            colors=norm_colors,
            linewidth=None if eff_lw is None else float(eff_lw),
            linestyle=eff_ls,
            alpha=float(alpha),
            autoscale_y=bool(autoscale_y),
            y_pad=float(y_pad),
            y_hysteresis=float(y_hysteresis),
            ylim=eff_ylim,
            downsample=str(downsample),
            max_points=int(max_points),
        )
        self._figure._has_streams = True
        return StreamPlot(
            self,
            stream_id,
            n_channels,
            auto_refresh=auto_refresh,
            refresh_hz=refresh_hz,
        )
