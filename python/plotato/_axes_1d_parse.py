"""Plot input parsing, style resolution, and WCS/transform emission helpers for Plotato Axes."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any
from ._typing import (
    CycleLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LineStyleLike,
    TransformLike,
)
import numpy as np
from . import data as _mp_data
from ._axes_helpers import (
    _ArtistHandle,
    _ArtistList,
    _coerce_single_color,
    _format_xarray_label,
    _is_duck_pint_quantity,
    _is_duck_xarray_dataarray,
    _normalize_linestyle_and_dashes,
)
from .rc import rc
from .wcs import _is_skycoord, _is_wcs_transform, transform_xy_for_wcs

if TYPE_CHECKING:
    pass


def _parse_mpl_fmt(fmt: str) -> tuple[str | None, str | None, str | None]:
    """Resolve ``_parse_mpl_fmt`` via the ``_axes_1d`` facade so monkeypatching works."""
    return sys.modules[f"{__package__}._axes_1d"]._parse_mpl_fmt(fmt)


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes1DParseMixin(_MixinBase):
    """Plot input parsing, style resolution, and WCS/transform emission helpers for Plotato Axes."""

    def _plot_parse_inputs(
        self,
        args: tuple[Any, ...],
        *,
        data: DataContainer,
        x: Any,
        y: Any,
        hue: DataKeyOrArray,
        by: DataKeyOrArray,
        eff_label: object,
        autoformat: bool,
    ) -> tuple[object, object, object, str | None, object, object]:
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
        raw_x_temporal: object = None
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
                except (AttributeError, OverflowError, TypeError, ValueError):
                    x = np.arange(x_probe.size, dtype=np.float64)

        if autoformat:
            self._apply_autoformat_labels(auto_xlabel, auto_ylabel)

        return data, x, y, fmt, eff_label, raw_x_temporal

    def _plot_resolve_style(
        self,
        *,
        data: DataContainer,
        y: DataKeyOrArray,
        hue: DataKeyOrArray,
        by: DataKeyOrArray,
        eff_means: bool,
        eff_medians: bool,
        fmt: str | None,
        color: str | None,
        c: str | None,
        linewidth: float | None,
        lw: float | None,
        linestyle: LineStyleLike,
        ls: LineStyleLike,
        dashes: object,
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
        cycle: CycleLike,
        cycle_kw: dict[str, object] | None,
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
        call_entries: list[dict[str, object]] | None = (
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

        def _cycle_prop(idx_i: int, key: str, explicit_val: object) -> object:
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
        transform: TransformLike,
        style: dict[str, Any],
        eff_label: Any,
        alpha: float,
        zorder: int | None,
        colorbar: GuidePlacement,
        colorbar_kw: dict[str, object] | None,
        legend: GuidePlacement,
        legend_kw: dict[str, object] | None,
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
