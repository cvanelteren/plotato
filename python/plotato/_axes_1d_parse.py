"""Plot input parsing, style resolution, and WCS/transform emission helpers for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
import sys
from typing import TYPE_CHECKING, Any
from ._typing import (
    ColorLike,
    ColorSequence,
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


def _resolve_markevery_indices(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    markevery: object,
) -> np.ndarray:
    """Resolve a Matplotlib ``markevery`` spec into 1D integer point indices."""
    n = min(x_arr.size, y_arr.size)
    if n == 0 or markevery is None:
        return np.arange(n, dtype=np.int64)
    if isinstance(markevery, (int, np.integer)) and not isinstance(markevery, bool):
        step = int(markevery)
        if step <= 0:
            raise ValueError(f"markevery int must be > 0, got {step}")
        return np.arange(0, n, step, dtype=np.int64)
    if isinstance(markevery, slice):
        return np.arange(n, dtype=np.int64)[markevery]
    if isinstance(markevery, (float, np.floating)):
        dist = float(markevery)
        if not np.isfinite(dist) or dist <= 0.0:
            raise ValueError(f"markevery float must be finite and > 0, got {dist}")
        return _markevery_by_arclength(x_arr[:n], y_arr[:n], 0.0, dist)
    if isinstance(markevery, tuple) and len(markevery) == 2:
        a, b = markevery
        if (
            isinstance(a, (int, np.integer))
            and not isinstance(a, bool)
            and isinstance(b, (int, np.integer))
            and not isinstance(b, bool)
        ):
            step = int(b)
            if step <= 0:
                raise ValueError(f"markevery step must be > 0, got {step}")
            return np.arange(int(a), n, step, dtype=np.int64)
        if isinstance(a, (int, float, np.number)) and isinstance(
            b, (int, float, np.number)
        ):
            return _markevery_by_arclength(x_arr[:n], y_arr[:n], float(a), float(b))
    arr = np.asarray(markevery)
    if arr.dtype == bool:
        if arr.size != n:
            raise ValueError(
                f"markevery boolean mask length ({arr.size}) != data length ({n})"
            )
        return np.flatnonzero(arr.ravel()).astype(np.int64)
    idxs = np.asarray(arr, dtype=np.int64).ravel()
    idxs = np.where(idxs < 0, idxs + n, idxs)
    return idxs[(idxs >= 0) & (idxs < n)]


def _markevery_by_arclength(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    start_frac: float,
    step_frac: float,
) -> np.ndarray:
    """Select indices spaced by fraction ``step_frac`` of the normalized data-path arc length.

    Unlike Matplotlib (which measures float ``markevery`` as a fraction of the
    axes bounding-box diagonal in display coordinates), Plotato normalizes each
    curve by its own finite ``(x, y)`` data span and total arc length so marker
    spacing remains invariant to plot-box aspect changes.
    """
    n = x_arr.size
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if n == 1:
        return np.array([0], dtype=np.int64)
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not np.any(finite):
        return np.empty(0, dtype=np.int64)
    x_span = max(float(np.nanmax(x_arr) - np.nanmin(x_arr)), 1e-12)
    y_span = max(float(np.nanmax(y_arr) - np.nanmin(y_arr)), 1e-12)
    dx = np.diff(x_arr) / x_span
    dy = np.diff(y_arr) / y_span
    seg = np.where(np.isfinite(dx) & np.isfinite(dy), np.hypot(dx, dy), 0.0)
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(cum[-1])
    if total <= 1e-15:
        return np.array([0], dtype=np.int64)
    norm_s = cum / total
    chosen: list[int] = []
    next_s = max(0.0, float(start_frac))
    step = max(1e-9, float(step_frac))
    for i in range(n):
        if finite[i] and float(norm_s[i]) >= next_s - 1e-12:
            chosen.append(i)
            next_s = float(norm_s[i]) + step
    return np.asarray(chosen, dtype=np.int64)


def _emit_line_with_markevery(
    ax: Any,
    x_num: np.ndarray,
    y_num: np.ndarray,
    *,
    markevery: object,
    marker: str,
    **line_kw: Any,
) -> int:
    """Emit a continuous line without markers plus a marker-only series at ``markevery`` indices."""
    from ._axes_helpers import _to_float_array

    x_m = _to_float_array(x_num).ravel()
    y_m = _to_float_array(y_num).ravel()
    eff_col = (
        line_kw["color"]
        if line_kw.get("color") is not None
        else ax._handle.next_cycle_color(ax._id)
    )
    kw_line = dict(line_kw, color=eff_col, marker=None, markevery=None)
    line_idx = int(ax._emit_line_or_negpos(x_m, y_m, **kw_line))
    idxs = _resolve_markevery_indices(x_m, y_m, markevery)
    if idxs.size > 0:
        ax._handle.add_line(
            ax._id,
            x_m[idxs],
            y_m[idxs],
            label=None,
            color=eff_col,
            linewidth=0.0,
            linestyle="none",
            marker=marker,
            markersize=line_kw.get("markersize"),
            markerfacecolor=line_kw.get("markerfacecolor"),
            markeredgecolor=line_kw.get("markeredgecolor"),
            markeredgewidth=line_kw.get("markeredgewidth"),
            alpha=line_kw["alpha"],
            zorder=line_kw.get("zorder"),
        )
    return line_idx


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


def _emit_plot_stroke_underlays(
    ax: Any,
    args: tuple[Any, ...],
    path_effects: Sequence[Any],
    base_kw: dict[str, Any],
    base_alpha: float,
) -> bool:
    """Emit wider underlay line passes for ``Stroke`` path effects; return True if Normal pass should be skipped."""
    strokes: list[tuple[float, str, float]] = []
    has_normal = False
    for eff in path_effects:
        ename = type(eff).__name__
        if ename == "Normal":
            has_normal = True
        elif ename == "Stroke" or hasattr(eff, "_gc"):
            gc = getattr(eff, "_gc", {}) or {}
            fg = gc.get("foreground", gc.get("color"))
            sw = gc.get("linewidth", gc.get("lw"))
            sa = gc.get("alpha", 1.0)
            if fg is not None and sw is not None:
                strokes.append(
                    (float(sw), str(fg), float(sa) if sa is not None else 1.0)
                )
    for sw, fg, sa in strokes:
        ax.plot(
            *args,
            **base_kw,
            label=None,
            color=fg,
            linewidth=sw,
            mec=fg,
            mfc=fg,
            mew=sw,
            alpha=base_alpha * sa,
            autoformat=False,
        )
    return bool(strokes and not has_normal)


def _extract_fast_1d_numpy_pair(
    ax: Any,
    args: tuple[Any, ...],
    extra_kwargs: dict[str, Any],
    checks: tuple[object, ...],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(x, y)`` when ``plot(x, y)`` qualifies for the 1D NumPy fast path, else ``None``."""
    if (
        len(args) != 2
        or ax._is_ternary
        or ax._wcs_frame is not None
        or extra_kwargs
        or any(v is not None and v is not False for v in checks)
    ):
        return None
    a0, a1 = args[0], args[1]
    if (
        type(a0) is np.ndarray
        and type(a1) is np.ndarray
        and a0.ndim == 1
        and a1.ndim == 1
        and a0.dtype.kind in "fiu"
        and a1.dtype.kind in "fiu"
    ):
        return (a0, a1)
    return None


def _project_ternary_plot_args(
    ax: Any, args: tuple[Any, ...], data: object, x: object, y: object
) -> tuple[Any, ...]:
    """Project barycentric ``(t, l, r[, fmt])`` positional args on ternary axes."""
    if not ax._is_ternary or data is not None or x is not None or y is not None:
        return args
    if len(args) == 3 and not isinstance(args[2], str):
        tx, ty = ax._project_ternary(args[0], args[1], args[2])
        return (tx, ty)
    if len(args) == 4 and isinstance(args[3], str):
        tx, ty = ax._project_ternary(args[0], args[1], args[2])
        return (tx, ty, args[3])
    return args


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


def _try_dispatch_plot_3d(
    ax: Any,
    args: tuple[object, ...],
    x: object,
    y: object,
    extra_kwargs: dict[str, object],
    style_3d: tuple[
        ColorLike | ColorSequence | None,
        ColorLike | ColorSequence | None,
        float | None,
        float | None,
        object,
        object,
        object,
        float,
        object,
    ],
    guides: tuple[object, object, object, object],
) -> _ArtistList | None:
    """Dispatch 3D ``ax.plot(x, y, z[, fmt])`` calls to ``plot3d``."""
    color, c, linewidth, lw, linestyle, ls, marker, alpha, eff_label = style_3d
    colorbar, colorbar_kw, legend, legend_kw = guides
    xs_kw = extra_kwargs.pop("xs", None)
    ys_kw = extra_kwargs.pop("ys", None)
    zs_kw = extra_kwargs.pop("zs", extra_kwargs.pop("z", None))
    x3: object = None
    y3: object = None
    z3: object = None
    fmt3: str | None = None
    if xs_kw is not None or ys_kw is not None or zs_kw is not None:
        x3 = (
            xs_kw
            if xs_kw is not None
            else (x if x is not None else (args[0] if len(args) >= 1 else None))
        )
        y3 = (
            ys_kw
            if ys_kw is not None
            else (y if y is not None else (args[1] if len(args) >= 2 else None))
        )
        z3 = (
            zs_kw
            if zs_kw is not None
            else (args[2] if len(args) >= 3 and not isinstance(args[2], str) else None)
        )
        if len(args) >= 3 and isinstance(args[2], str):
            fmt3 = args[2]
        elif len(args) >= 4 and isinstance(args[3], str):
            fmt3 = args[3]
    elif len(args) == 3 and not isinstance(args[2], str):
        x3, y3, z3 = args[0], args[1], args[2]
    elif len(args) == 4 and not isinstance(args[2], str) and isinstance(args[3], str):
        x3, y3, z3, fmt3 = args[0], args[1], args[2], args[3]
    if x3 is None or y3 is None or z3 is None:
        return None
    fmt_col, fmt_mk, fmt_ls = (
        _parse_mpl_fmt(fmt3) if fmt3 is not None else (None, None, None)
    )
    raw_col: ColorLike | ColorSequence | None = (
        color if color is not None else (c if c is not None else fmt_col)
    )
    col_str = _coerce_single_color(raw_col) if raw_col is not None else None
    eff_lw = linewidth if linewidth is not None else lw
    raw_ls = linestyle if linestyle is not None else (ls if ls is not None else fmt_ls)
    eff_dashes = extra_kwargs.get("dashes")
    eff_ls_str, _, _ = _normalize_linestyle_and_dashes(raw_ls, dashes=eff_dashes)
    eff_mk = marker if marker is not None else fmt_mk
    lbl_str = (
        eff_label
        if (eff_label is None or isinstance(eff_label, str))
        else str(eff_label)
    )
    if eff_ls_str != "none" or eff_mk is None:
        ax.plot3d(
            x3,
            y3,
            z3,
            color=col_str,
            linewidth=eff_lw,
            linestyle=raw_ls,
            dashes=eff_dashes,
            alpha=alpha,
            label=lbl_str,
        )
    if eff_mk is not None and str(eff_mk).strip().lower() not in ("", "none"):
        ax.scatter3d(
            x3,
            y3,
            z3,
            color=col_str,
            marker=str(eff_mk),
            alpha=alpha,
            label=lbl_str if eff_ls_str == "none" else None,
        )
    ax._maybe_add_guides(
        None,
        colorbar=colorbar,
        colorbar_kw=colorbar_kw,
        legend=legend,
        legend_kw=legend_kw,
    )
    h3 = _ArtistHandle(
        ax,
        kind="line",
        label=lbl_str,
        color=col_str,
        linewidth=eff_lw,
        linestyle=eff_ls_str,
        marker=str(eff_mk) if eff_mk is not None else None,
        alpha=alpha,
    )
    ax.lines.append(h3)
    return _ArtistList(ax, [h3])
