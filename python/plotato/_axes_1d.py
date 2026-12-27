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
        """Plot 2D lines and/or markers with UltraPlot cycling, ``data=``/``hue=``, and uncertainty bands.

        Parameters
        ----------
        *args : array-like or str
            ``(y,)``, ``(x, y)``, ``(x, y, fmt)``, or repeated ``(x1, y1, fmt1, ...)`` groups.
        data : DataFrame, Dataset, or mapping, optional
            Tabular or xarray container referenced by ``x``, ``y``, and ``hue``/``by`` keys.
        color, linewidth, linestyle, marker, alpha : Any, optional
            Line and marker styling (aliases ``c``, ``lw``, ``ls``, ``ms``).
        label, labels : str or sequence of str, optional
            Legend entry label(s).
        rasterize : bool, default False
            When ``True``, delegate to :meth:`datashade` with ``kind="lines"`` for
            high-speed pure-Rust raster aggregation of millions of line segments.

        Returns
        -------
        _ArtistList or Mappable
            List-like handle collection of the plotted line artist(s), or a ``Mappable``
            when ``rasterize=True``.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.plot([0, 1, 2], [0, 1, 4], color="#1f77b4", label="quadratic")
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
        """Plot lines with swapped positional order `(y, x)` (or `(y,)` with `x = arange(len(y))`)."""
        if x is None:
            y_arr = np.asarray(y)
            x_arr = np.arange(len(y_arr), dtype=np.float64)
            return self.plot(x_arr, y, _auto_reverse_axis="y", **kwargs)
        return self.plot(x, y, _auto_reverse_axis="y", **kwargs)

    plotx = linex

    def semilogx(self, *args: Any, base: float = 10.0, **kwargs: Any) -> Axes:
        """Plot lines with a logarithmic X axis."""
        self.plot(*args, **kwargs)
        self.set_xscale("log", base=float(base))
        return self

    def semilogy(self, *args: Any, base: float = 10.0, **kwargs: Any) -> Axes:
        """Plot lines with a logarithmic Y axis."""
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
        """Plot lines with logarithmic X and Y axes."""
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
        """Draw a 2D (or ternary barycentric) scatter plot with optional color and size mapping.

        Parameters
        ----------
        *args : array-like
            ``(x, y)``, ``(x, y, s)``, or ``(x, y, s, c)`` positional coordinates.
        s : float or array-like, optional
            Marker area(s) in ``pt**2``.
        c, cmap, vmin, vmax : Any, optional
            Color spec or numeric array mapped through ``cmap`` (returns a ``Mappable``).
        data, hue, by : Any, optional
            Optional DataFrame/mapping container and grouping variable.
        zorder : int or float, optional
            Drawing layer order (rounded to the nearest integer layer).
        rasterize : bool, default False
            When ``True``, delegate to :meth:`datashade` with ``kind="points"`` for
            high-speed pure-Rust raster aggregation of millions of points.

        Returns
        -------
        Mappable or _ArtistHandle
            ``Mappable`` when ``c`` is numeric or ``rasterize=True`` (for ``colorbar``),
            otherwise an artist handle.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> m = ax.scatter(x, y, c=z, s=36, cmap="viridis")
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
        """Plot a 2D scatter plot with swapped positional order `(y, x)` (or `(y,)` with `x = arange(len(y))`)."""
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
        """Plot data points with symmetric or asymmetric horizontal and/or vertical error bars.

        Parameters
        ----------
        x, y : array-like
            Data point coordinates (or column names when ``data=`` is provided).
        yerr, xerr : float or array-like, optional
            Scalar, 1D symmetric, or ``(2, N)`` asymmetric error extents.
        fmt : str, default ""
            Matplotlib format string for data points/line (e.g. ``"o"``, ``"r--s"``, ``"none"``).
        ecolor : str, optional
            Stroke color for error bars (defaults to data color).
        elinewidth, capthick : float, optional
            Error bar stem and cap line width in points.
        capsize : float, default 3.0
            Error bar cap half-length in points.
        marker, color, linestyle, label : Any, optional
            Marker symbol, stroke color, connecting line style, and legend label.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.errorbar(x, y, yerr=sigma, fmt="o", ecolor="red", capsize=3.0, label="Obs")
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
        """Draw a discrete stem plot connecting points vertically to a baseline.

        Parameters
        ----------
        *args : array-like
            ``(y,)`` or ``(x, y)`` coordinates (or use ``data=``, ``x=``, ``y=``).
        bottom : float, default 0.0
            Y-coordinate of the horizontal baseline.
        color, line_color, marker_color : str, optional
            Stem and marker stroke colors.
        label : str, optional
            Legend entry label.

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.stem([0, 1, 2, 3], [1.0, -0.5, 0.8, 0.2], bottom=0.0)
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
        """Draw horizontal discrete stems using `hlines` and `scatter`."""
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
        """Add a horizontal reference line across the axes."""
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
        """Add a vertical reference line across the axes."""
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
        """Plot a color-graded polyline colored by scalar values `c`, `values`, or explicit `color`."""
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
        """Plot a piecewise-constant step curve.

        Parameters
        ----------
        x : array-like
            Monotonic x coordinates (or y values when ``y`` is omitted).
        y : array-like, optional
            Y values at each step coordinate.
        where : {"pre", "mid", "post"}, default "pre"
            Where each vertical step transition occurs relative to ``x``.
        **kwargs : Any
            Line styling forwarded to ``plot(...)`` (``color``, ``lw``, ``ls``, ``label``).

        Returns
        -------
        Axes
            This axes for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.step([0, 1, 2, 3], [1, 3, 2, 4], where="post", label="CDF")
        """
        from . import extra_plots as _extra_plots

        return _extra_plots.step(self, x, y=y, where=where, **kwargs)

    def stepx(self, y: Any, x: Any = None, where: str = "pre", **kwargs: Any) -> Axes:
        """Plot an axis-swapped step curve along `y`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.stepx(self, y, x=x, where=where, **kwargs)

    def hlines(self, y: Any, xmin: Any, xmax: Any, **kwargs: Any) -> Axes:
        """Draw horizontal line segments at `y` from `xmin` to `xmax`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.hlines(self, y, xmin, xmax, **kwargs)

    def vlines(self, x: Any, ymin: Any, ymax: Any, **kwargs: Any) -> Axes:
        """Draw vertical line segments at `x` from `ymin` to `ymax`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.vlines(self, x, ymin, ymax, **kwargs)

    def lollipop(self, x: Any, y: Any = None, **kwargs: Any) -> Axes:
        """Draw a vertical lollipop chart."""
        from . import extra_plots as _extra_plots

        return _extra_plots.lollipop(self, x, y=y, **kwargs)

    def lollipoph(self, y: Any, x: Any = None, **kwargs: Any) -> Axes:
        """Draw a horizontal lollipop chart."""
        from . import extra_plots as _extra_plots

        return _extra_plots.lollipoph(self, y, x=x, **kwargs)

    def stairs(self, values: Any, edges: Any = None, **kwargs: Any) -> Axes:
        """Draw a stepwise-constant stair plot."""
        from . import extra_plots as _extra_plots

        return _extra_plots.stairs(self, values, edges, **kwargs)

    def eventplot(self, positions: Any, **kwargs: Any) -> Axes:
        """Draw identical parallel tick lines at the given event positions."""
        from . import extra_plots as _extra_plots

        return _extra_plots.eventplot(self, positions, **kwargs)

    def axline(self, xy1: Any, xy2: Any = None, **kwargs: Any) -> Axes:
        """Draw an infinitely extended straight line through `xy1` and `xy2` or with `slope`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.axline(self, xy1, xy2=xy2, **kwargs)

    def arrow(self, x: float, y: float, dx: float, dy: float, **kwargs: Any) -> Axes:
        """Draw an arrow from `(x, y)` to `(x + dx, y + dy)`."""
        from . import extra_plots as _extra_plots

        return _extra_plots.arrow(self, x, y, dx, dy, **kwargs)

    def table(self, cellText: Any = None, **kwargs: Any) -> Axes:
        """Render a tabular summary grid attached to the axes."""
        from . import extra_plots as _extra_plots

        return _extra_plots.table(self, cellText=cellText, **kwargs)

    def specgram(self, x: Any, **kwargs: Any) -> Mappable:
        """Plot a spectrogram of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.specgram(self, x, **kwargs)

    def psd(self, x: Any, **kwargs: Any) -> Any:
        """Plot the power spectral density of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.psd(self, x, **kwargs)

    def csd(self, x: Any, y: Any, **kwargs: Any) -> Any:
        """Plot the cross spectral density of two 1D signals."""
        from . import extra_plots as _extra_plots

        return _extra_plots.csd(self, x, y, **kwargs)

    def cohere(self, x: Any, y: Any, **kwargs: Any) -> Any:
        """Plot the coherence between two 1D signals."""
        from . import extra_plots as _extra_plots

        return _extra_plots.cohere(self, x, y, **kwargs)

    def acorr(self, x: Any, **kwargs: Any) -> Any:
        """Plot the autocorrelation of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.acorr(self, x, **kwargs)

    def xcorr(self, x: Any, y: Any, **kwargs: Any) -> Any:
        """Plot the cross-correlation between two 1D signals."""
        from . import extra_plots as _extra_plots

        return _extra_plots.xcorr(self, x, y, **kwargs)

    def magnitude_spectrum(self, x: Any, **kwargs: Any) -> Any:
        """Plot the magnitude spectrum of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.magnitude_spectrum(self, x, **kwargs)

    def phase_spectrum(self, x: Any, **kwargs: Any) -> Any:
        """Plot the unwrapped phase spectrum of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.phase_spectrum(self, x, **kwargs)

    def angle_spectrum(self, x: Any, **kwargs: Any) -> Any:
        """Plot the wrapped angle spectrum of a 1D signal."""
        from . import extra_plots as _extra_plots

        return _extra_plots.angle_spectrum(self, x, **kwargs)

    def correlation_to_angle(self, corr: Any) -> float | np.ndarray:
        """Convert correlation coefficient(s) in `[-1, 1]` to angle(s) in radians."""
        arr = np.asarray(corr, dtype=np.float64)
        ang = np.arccos(np.clip(arr, -1.0, 1.0))
        if np.isscalar(corr):
            return float(ang.item())
        return ang

    def plot_corr(self, correlation: Any, stddev: Any, **kwargs: Any) -> Axes:
        """Plot `(correlation, stddev)` curve/markers on a Taylor diagram axes."""
        return _plot_types.plot_corr(self, correlation, stddev, **kwargs)

    def scatter_corr(
        self, correlation: Any, stddev: Any, **kwargs: Any
    ) -> Mappable | Axes:
        """Scatter `(correlation, stddev)` markers on a Taylor diagram axes."""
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
        """Create a fixed-capacity ring-buffer streaming telemetry plot on this axes.

        Parameters
        ----------
        capacity : int, default 4096
            Fixed ring-buffer capacity (samples per channel). Memory is
            pre-allocated once with zero heap reallocation on steady-state pushes.
        window : float, optional
            Sliding X-axis window width in data units (for example seconds).
            Pass ``None`` to show all samples currently retained in the ring buffer.
        channels : int, default 1
            Number of synchronized Y channels sharing the X ring buffer.
            Automatically inferred from ``labels`` or ``colors`` if longer.
        label : str, optional
            Legend label for a single-channel stream.
        labels : sequence of str or None, optional
            Per-channel legend labels for a multi-channel stream.
        color : color-like, optional
            Explicit color for a single-channel stream (defaults to active cycle).
        colors : sequence of color-like, optional
            Per-channel explicit colors for a multi-channel stream.
        linewidth, lw : float, optional
            Line width in points (defaults to active theme line width).
        linestyle, ls : str, optional
            Line style specification (for example ``'-'``, ``'--'``, ``':'``).
        alpha : float, default 1.0
            Line opacity in ``[0.0, 1.0]``.
        autoscale_y : bool, default True
            Dynamically auto-range the Y-axis with padded hysteresis when ``ylim``
            is not fixed.
        y_pad : float, default 0.08
            Fractional padding added above and below visible Y bounds.
        y_hysteresis : float, default 0.2
            Hysteresis deadband in ``[0.0, 0.99]`` preventing Y-axis jitter on
            small oscillations so unchanged axes skip layout recalculation.
        ylim : (float, float), optional
            Explicit fixed Y-axis limits ``(ymin, ymax)``.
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
