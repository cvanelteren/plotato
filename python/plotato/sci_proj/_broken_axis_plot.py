"""Line plotting across broken-axis segments for :class:`BrokenAxes`."""

from __future__ import annotations

import logging

from collections.abc import Sequence
from typing import Any
from .._typing import (
    ColorLike,
    ColorSequence,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LabelLike,
)

import numpy as np

from .._bridge import axes_bridge
from .._axes_helpers import (
    _ArtistHandle,
    _coerce_single_color,
    _parse_mpl_fmt,
    _to_float_array,
)
from ..data import (
    extract_grouped_hue,
    to_numeric_or_categorical,
)
from ..rc import rc
from ._broken_axis_grid import _is_tabular_data_obj, _resolve_2d_labels
from ._broken_axis_scatter import _BrokenAxesScatterMixin
from ._broken_axis_segments import (
    _BrokenArtistList,
    _expand_step_runs,
    _normalize_step_mode,
    _pop_alias,
)
from ._common import first_not_none

_LOGGER = logging.getLogger("plotato")


class _BrokenAxesPlotMixin(_BrokenAxesScatterMixin):
    """Mixin providing :meth:`plot` on :class:`BrokenAxes`."""

    def plot(
        self,
        *args: Any,
        data: DataContainer | None = None,
        x: DataKeyOrArray | None = None,
        y: DataKeyOrArray | None = None,
        hue: DataKeyOrArray | None = None,
        by: DataKeyOrArray | None = None,
        label: LabelLike | None = None,
        color: ColorLike | ColorSequence | None = None,
        linewidth: float | None = None,
        linestyle: str | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        alpha: float = 1.0,
        step: str | None = None,
        zorder: int | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> _BrokenArtistList:
        """Plot 2D lines and/or markers automatically split across broken segments.

        Clips and broadcasts each curve across every matching sub-axes cell,
        maintaining consistent series colors, deduplicated legend handles, and
        synchronized limits along any unbroken axis.

        Parameters
        ----------
        *args : Any
            Matplotlib-style positional series arguments: ``(y,)``, ``(x, y)``,
            ``(x, y, fmt)``, multiple ``(x, y[, fmt])`` groups, or a single
            tabular DataFrame/mapping when ``data`` is omitted.
        data : DataFrame, Mapping, or None, optional
            Optional tabular dataset (pandas/Polars DataFrame, PyArrow Table,
            or column dict) used to resolve column-name strings in ``x``, ``y``,
            ``hue``, or ``by``.
        x : array-like, str, or None, optional
            1D x-axis coordinates (numeric or datetime) or a column name in
            ``data``.
        y : array-like, str, or None, optional
            1D or 2D y-axis series values matching ``x`` or a column name in
            ``data``.
        hue : array-like, str, or None, optional
            Optional categorical grouping variable (array or column name in
            ``data``) splitting the data into color-cycled traces.
        by : array-like, str, or None, optional
            Alias for ``hue`` grouping rows into separate labeled curves.
        label : str, sequence of str, or None, optional
            Legend label (or sequence of labels for multi-column ``y``).
        color : str, tuple, sequence of colors, or None, optional
            Stroke color(s) overriding the broken-axes color cycle.
        linewidth : float or None, optional
            Line stroke width in points.
        linestyle : str or None, optional
            Dash pattern (e.g. ``'-'``, ``'--'``, ``':'``, ``'-.'``).
        marker : str or None, optional
            Marker glyph placed at data vertices (e.g. ``'o'``, ``'s'``).
        markersize : float or None, optional
            Marker size in points.
        alpha : float, default 1.0
            Line and marker opacity in ``[0, 1]``.
        step : {'pre', 'post', 'mid'} or None, optional
            Optional step-function interpolation mode.
        zorder : int or None, optional
            Drawing order for the line series.
        legend : bool, str, or None, optional
            When truthy, add a unified deduplicated legend across the broken
            panels.
        legend_kw : dict or None, optional
            Additional keyword arguments forwarded to :meth:`legend`.
        **kwargs : Any
            Additional styling and Plotato line keyword arguments forwarded to
            each underlying ``ax.plot()`` call (such as ``lw``, ``ls``, ``ms``,
            ``cycle``, ``means``, ``medians``, or ``shadedata``).

        Returns
        -------
        _BrokenArtistList
            Collection of created artist handles whose ``.format(...)`` chains
            back to this :class:`BrokenAxes`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> t = np.concatenate([np.linspace(0.0, 10.0, 60), np.linspace(90.0, 100.0, 60)])
        >>> signal = np.where(t < 20.0, 1.8 * np.exp(-0.25 * t), 0.15 + 0.6 * np.exp(-0.3 * (t - 90.0)))
        >>> bax = broken_axes(xlims=[(0.0, 10.0), (90.0, 100.0)], refwidth=4.6)
        >>> bax.plot(t, signal, color="#1d4ed8", linewidth=1.8, label="Transient response")
        >>> bax.format(xlabel="Time ($t$, s)", ylabel="Voltage ($V$, mV)", legend="ur")
        >>> bax.save("broken_axes_plot.svg")
        """
        kw = dict(kwargs)
        eff_label = first_not_none(kw.pop("labels", None), label)

        if len(args) > 3 and data is None and x is None and y is None:
            fwd: dict[str, Any] = dict(
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                marker=marker,
                markersize=markersize,
                alpha=alpha,
                step=step,
                zorder=zorder,
                **kw,
            )
            seq_lbls = (
                list(eff_label)
                if isinstance(eff_label, Sequence)
                and not isinstance(eff_label, (str, bytes))
                else None
            )
            handles: list[_ArtistHandle] = []
            i = grp = 0
            while i < len(args):
                n_take = (
                    3
                    if (i + 2 < len(args) and isinstance(args[i + 2], str))
                    else min(2, len(args) - i)
                )
                g_lbl = (
                    (seq_lbls[grp] if grp < len(seq_lbls) else None)
                    if seq_lbls is not None
                    else eff_label
                )
                handles.extend(self.plot(*args[i : i + n_take], label=g_lbl, **fwd))
                i += n_take
                grp += 1
            if legend:
                self.legend(**(legend_kw or {}))
            return _BrokenArtistList(self, handles)

        fmt: str | None = None
        if len(args) == 1:
            if (
                data is None
                and any(v is not None for v in (x, y, hue, by))
                and _is_tabular_data_obj(args[0])
            ):
                data = args[0]
            else:
                y = args[0]
        elif len(args) == 2:
            if isinstance(args[1], str) and data is None and x is None and y is None:
                y, fmt = args[0], args[1]
            else:
                x, y = args[0], args[1]
        elif len(args) == 3:
            x, y, fmt = args
        elif len(args) > 3:
            raise TypeError(
                f"plot() expected at most 3 positional arguments, got {len(args)}"
            )

        if data is None and x is None and y is not None and hasattr(y, "index"):
            if hasattr(y, "columns"):
                x = getattr(y, "index")
            elif hasattr(y, "name"):
                x = getattr(y, "index")
                if eff_label is None and getattr(y, "name", None) is not None:
                    eff_label = str(getattr(y, "name"))

        fmt_col, fmt_mk, fmt_ls = _parse_mpl_fmt(fmt) if fmt else (None, None, None)
        r_col = _coerce_single_color(first_not_none(color, kw.pop("c", None), fmt_col))
        r_lw = first_not_none(
            linewidth,
            kw.pop("lw", None),
            float(rc["linewidth"]) if rc.is_explicit("linewidth") else None,
        )
        r_ls = first_not_none(linestyle, kw.pop("ls", None), fmt_ls)
        r_mk = first_not_none(marker, fmt_mk)
        r_ms = first_not_none(markersize, kw.pop("ms", None))
        r_mfc = _coerce_single_color(_pop_alias(kw, "markerfacecolor", "mfc"))
        r_mec = _coerce_single_color(_pop_alias(kw, "markeredgecolor", "mec"))
        raw_mew = _pop_alias(kw, "markeredgewidth", "mew")
        r_mew = float(raw_mew) if raw_mew is not None else None
        r_step = first_not_none(step, kw.pop("drawstyle", None))
        negpos = bool(kw.pop("negpos", False))
        negcolor, poscolor = kw.pop("negcolor", None), kw.pop("poscolor", None)
        cycle, cycle_kw = kw.pop("cycle", None), kw.pop("cycle_kw", None)

        n_cyc_hint = 1
        if data is None and hue is None and by is None and y is not None:
            try:
                if (y_pr := np.asarray(y)).ndim == 2:
                    n_cyc_hint = int(y_pr.shape[1])
            except (TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "_broken_axis_plot.plot: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
        call_entries = self._resolve_call_cycle(cycle, cycle_kw, n_items=n_cyc_hint)
        created: list[_ArtistHandle] = []

        def _emit(
            x_f: np.ndarray, y_f: np.ndarray, lbl_str: str | None, idx: int
        ) -> None:
            ent = call_entries[idx % len(call_entries)] if call_entries else {}
            g_col = (
                r_col
                if r_col is not None
                else ent.get("color", self._next_cycle_color())
            )
            g_ls = first_not_none(r_ls, ent.get("linestyle"))
            g_lw = first_not_none(r_lw, ent.get("linewidth"))
            g_mk = first_not_none(r_mk, ent.get("marker"))
            g_ms = first_not_none(r_ms, ent.get("markersize"))
            g_alpha = float(ent.get("alpha", alpha))

            mk_kw = {
                "marker": g_mk,
                "markersize": g_ms,
                "markerfacecolor": r_mfc,
                "markeredgecolor": r_mec,
                "markeredgewidth": r_mew,
            }
            no_mk = {"marker": None, "markersize": None}
            has_mk = g_mk is not None and str(g_mk).strip().lower() not in ("", "none")
            line_hidden = g_ls is not None and str(g_ls).strip().lower() in ("", "none")

            if r_step and not line_hidden and x_f.size >= 2:
                line_x, line_y = _expand_step_runs(
                    x_f,
                    y_f,
                    valid=np.isfinite(x_f) & np.isfinite(y_f),
                    mode=str(r_step),
                )
            else:
                if r_step and not line_hidden:
                    _normalize_step_mode(str(r_step))
                line_x, line_y = x_f, y_f

            split_grid = self._split_xy_grid(line_x, line_y)
            labeled = emitted = False
            sep_mk = has_mk and not line_hidden
            base_kw = {
                "color": g_col,
                "linewidth": g_lw,
                "alpha": g_alpha,
                "step": None,
                "zorder": zorder,
                "negpos": negpos,
                "negcolor": negcolor,
                "poscolor": poscolor,
            }

            for r in range(self._nrows):
                for c_idx in range(self._ncols):
                    ax = self.axs[r, c_idx]
                    sx, sy = split_grid[r][c_idx]
                    pt_mask = (
                        self._filter_points_mask(x_f, y_f, r, c_idx) if has_mk else None
                    )
                    has_line = sx.size > 0 and bool(
                        np.any(np.isfinite(sx) & np.isfinite(sy))
                    )
                    has_pts = pt_mask is not None and bool(np.any(pt_mask))
                    if not has_line and not has_pts:
                        continue
                    if line_hidden:
                        if has_pts and pt_mask is not None:
                            ax._emit_line_or_negpos(
                                x_f[pt_mask],
                                y_f[pt_mask],
                                label=lbl_str if not labeled else None,
                                linestyle="none",
                                **mk_kw,
                                **base_kw,
                            )
                            self._record_unbroken_values(x_f[pt_mask], y_f[pt_mask])
                            labeled = emitted = True
                    elif sep_mk:
                        if has_line:
                            ax._emit_line_or_negpos(
                                sx, sy, label=None, linestyle=g_ls, **no_mk, **base_kw
                            )
                            self._record_unbroken_values(sx, sy)
                            emitted = True
                        if has_pts and pt_mask is not None:
                            ax._emit_line_or_negpos(
                                x_f[pt_mask],
                                y_f[pt_mask],
                                label=None,
                                linestyle="none",
                                **mk_kw,
                                **base_kw,
                            )
                            self._record_unbroken_values(x_f[pt_mask], y_f[pt_mask])
                            emitted = True
                    elif has_line:
                        ax._emit_line_or_negpos(
                            sx,
                            sy,
                            label=lbl_str if not labeled else None,
                            linestyle=g_ls,
                            **no_mk,
                            **base_kw,
                        )
                        self._record_unbroken_values(sx, sy)
                        labeled = emitted = True

            self._sync_unbroken_limits()
            fin_y = y_f[np.isfinite(y_f)]
            swatch_col = (
                (
                    (negcolor or "#d62728")
                    if (fin_y.size and not np.any(fin_y >= 0.0))
                    else (poscolor or "#1f77b4")
                )
                if negpos
                else g_col
            )
            if lbl_str is not None and (not labeled or not emitted):
                empty = np.empty(0, dtype=np.float64)
                axes_bridge(self.axs[0, 0]).add_line(
                    empty,
                    empty,
                    label=lbl_str,
                    color=swatch_col,
                    linewidth=g_lw,
                    linestyle=g_ls,
                    alpha=g_alpha,
                    step=None,
                    zorder=zorder,
                    **mk_kw,
                )
            created.append(
                _ArtistHandle(
                    self.axs[0, 0],
                    kind="line",
                    label=lbl_str,
                    color=swatch_col,
                    linewidth=g_lw,
                    linestyle=g_ls,
                    drawstyle=r_step,
                    alpha=g_alpha,
                    **mk_kw,
                )
            )

        if data is None and hue is None and by is None and y is not None:
            try:
                y_arr = _to_float_array(y)
            except (TypeError, ValueError):
                y_arr = None
            if y_arr is not None and y_arr.ndim == 2:
                x_2d: np.ndarray | None = None
                if x is None:
                    x_num, x_cats, x_dt = (
                        np.arange(y_arr.shape[0], dtype=np.float64),
                        None,
                        False,
                    )
                elif np.asarray(x).ndim == 2:
                    x_2d = _to_float_array(x)
                    x_num, x_cats, x_dt = x_2d[:, 0], None, False
                else:
                    x_num, x_cats, x_dt = to_numeric_or_categorical(x)
                self._sync_axis_types(x_cats, None, x_dt, False)
                mat = (
                    (y_arr if y_arr.shape[0] == x_2d.shape[0] else y_arr.T)
                    if x_2d is not None
                    else (
                        y_arr
                        if y_arr.shape[0] == x_num.size
                        else (y_arr.T if y_arr.shape[1] == x_num.size else y_arr)
                    )
                )
                n_cols = (
                    min(x_2d.shape[1], mat.shape[1])
                    if x_2d is not None
                    else mat.shape[1]
                )
                lbls = _resolve_2d_labels(y, eff_label, n_cols)
                for ci in range(n_cols):
                    col_x = _to_float_array(
                        x_2d[:, ci] if x_2d is not None else x_num
                    ).ravel()
                    col_y = _to_float_array(mat[:, ci]).ravel()
                    if col_x.size != col_y.size:
                        raise ValueError(
                            f"x ({col_x.size}) and y ({col_y.size}) must have the same length"
                        )
                    _emit(col_x, col_y, lbls[ci] if ci < len(lbls) else None, ci)
                if legend:
                    self.legend(**(legend_kw or {}))
                return _BrokenArtistList(self, created)

        for idx, (hue_label, grp) in enumerate(
            extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        ):
            x_f, y_f = self._coerce_xy_pair(
                grp["x"], grp["y"], name="plot", auto_x=True
            )
            grp_lbl = (
                str(hue_label)
                if hue_label is not None
                else (str(eff_label) if eff_label is not None else None)
            )
            _emit(x_f, y_f, grp_lbl, idx)

        if legend:
            self.legend(**(legend_kw or {}))
        return _BrokenArtistList(self, created)
