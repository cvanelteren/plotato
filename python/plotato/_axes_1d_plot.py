"""Primary `plot` and horizontal `linex` methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
import numpy as np
from ._axes_1d_emit import _plot_fast_1d_numpy
from ._axes_1d_parse import (
    _emit_plot_stroke_underlays,
    _extract_fast_1d_numpy_pair,
    _parse_mpl_fmt,
    _project_ternary_plot_args,
    _try_dispatch_plot_3d,
)
from ._axes_helpers import (
    Mappable,
    _coerce_single_color,
    _coerce_zorder,
    _ArtistHandle,
    _ArtistList,
    _normalize_linestyle_and_dashes,
    _to_float_array,
)
from ._typing import (
    ArrayLike,
    ColorLike,
    ColorSequence,
    CycleLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LabelLike,
    LineStyleLike,
    MarkerLike,
    StepWhere,
    TransformLike,
)
from .data import (
    extract_grouped_hue,
    to_numeric_or_categorical,
)
from .rc import rc

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes1DPlotMixin(_MixinBase):
    """Primary `plot` and horizontal `linex` methods for Plotato Axes."""

    def plot(
        self,
        *args: ArrayLike | str,
        data: DataContainer | None = None,
        x: DataKeyOrArray | None = None,
        y: DataKeyOrArray | None = None,
        hue: DataKeyOrArray | None = None,
        by: DataKeyOrArray | None = None,
        label: LabelLike | None = None,
        labels: Sequence[str] | None = None,
        color: ColorLike | ColorSequence | None = None,
        c: ColorLike | ColorSequence | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: LineStyleLike | None = None,
        ls: LineStyleLike | None = None,
        dashes: Sequence[float] | None = None,
        solid_capstyle: str | None = None,
        dash_capstyle: str | None = None,
        marker: MarkerLike | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        mec: ColorLike | None = None,
        markeredgecolor: ColorLike | None = None,
        mfc: ColorLike | None = None,
        markerfacecolor: ColorLike | None = None,
        mew: float | None = None,
        markeredgewidth: float | None = None,
        markevery: object = None,
        markercolor: ColorLike | None = None,
        path_effects: Sequence[Any] | None = None,
        alpha: float = 1.0,
        step: StepWhere | str | None = None,
        drawstyle: str | None = None,
        transform: TransformLike | None = None,
        zorder: int | float | None = None,
        negpos: bool = False,
        negcolor: ColorLike | None = None,
        poscolor: ColorLike | None = None,
        autoformat: bool | None = None,
        means: bool = False,
        medians: bool = False,
        mean: bool = False,
        median: bool = False,
        barstds: bool | float | Sequence[float] | None = None,
        boxstds: bool | float | Sequence[float] | None = None,
        shadestds: bool | float | Sequence[float] | None = None,
        fadestds: bool | float | Sequence[float] | None = None,
        barpctiles: bool | float | Sequence[float] | None = None,
        boxpctiles: bool | float | Sequence[float] | None = None,
        shadepctiles: bool | float | Sequence[float] | None = None,
        fadepctiles: bool | float | Sequence[float] | None = None,
        cycle: CycleLike | None = None,
        cycle_kw: dict[str, object] | None = None,
        inbounds: bool | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
        rasterize: bool = False,
        **extra_kwargs: object,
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
        markevery : int, float, slice, tuple, sequence of int, or None, optional
            Subsample specification selecting which vertices receive markers
            (e.g. ``5``, ``[0, 2, 4]``, ``slice(1, None, 3)``, or arc-length
            fraction ``0.1``).
        markercolor : str or None, optional
            UltraPlot shorthand setting both ``markerfacecolor`` and
            ``markeredgecolor`` when not explicitly provided.
        path_effects : sequence of PathEffect or None, optional
            Matplotlib-compatible path effects (supporting ``Stroke`` outline
            halos paired with ``Normal``).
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
        zorder = _coerce_zorder(zorder)
        if markercolor is not None:
            if mfc is None and markerfacecolor is None:
                markerfacecolor = markercolor
            if mec is None and markeredgecolor is None:
                markeredgecolor = markercolor
        if path_effects is not None and _emit_plot_stroke_underlays(
            self,
            args,
            path_effects,
            dict(
                data=data,
                x=x,
                y=y,
                hue=hue,
                by=by,
                linestyle=linestyle,
                ls=ls,
                dashes=dashes,
                solid_capstyle=solid_capstyle,
                dash_capstyle=dash_capstyle,
                marker=marker,
                markersize=markersize,
                ms=ms,
                step=step,
                drawstyle=drawstyle,
                transform=transform,
                zorder=zorder,
                cycle=cycle,
                cycle_kw=cycle_kw,
            ),
            float(alpha),
        ):
            return _ArtistList(self, self.lines[-1:] if self.lines else [])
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
        if self._is_3d and data is None:
            res_3d = _try_dispatch_plot_3d(
                self,
                args,
                x,
                y,
                extra_kwargs,
                (color, c, linewidth, lw, linestyle, ls, marker, alpha, eff_label),
                (colorbar, colorbar_kw, legend, legend_kw),
            )
            if res_3d is not None:
                return res_3d

        eff_means = bool(means or mean)
        eff_medians = bool(medians or median)

        fast_pair = _extract_fast_1d_numpy_pair(
            self,
            args,
            extra_kwargs,
            (
                data,
                x,
                y,
                hue,
                by,
                transform,
                negpos,
                cycle,
                cycle_kw,
                eff_means,
                eff_medians,
                barstds,
                boxstds,
                shadestds,
                fadestds,
                barpctiles,
                boxpctiles,
                shadepctiles,
                fadepctiles,
            ),
        )
        if fast_pair is not None:
            return _plot_fast_1d_numpy(
                self,
                fast_pair[0],
                fast_pair[1],
                autoformat_eff=autoformat_eff,
                eff_label=eff_label,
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
                markevery=markevery,
                alpha=alpha,
                step=step,
                drawstyle=drawstyle,
                zorder=zorder,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )

        args = _project_ternary_plot_args(self, args, data, x, y)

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
                    markevery=markevery,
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
                if isinstance(sub_res, list):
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

        stat_flags = (
            eff_means,
            eff_medians,
            barstds,
            boxstds,
            shadestds,
            fadestds,
            barpctiles,
            boxpctiles,
            shadepctiles,
            fadepctiles,
        )
        has_stat_reduction = any(v is not None and v is not False for v in stat_flags)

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
                    markevery=markevery,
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
            s_idx = self._emit_line_or_negpos(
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
                markevery=markevery,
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

    def linex(
        self, y: ArrayLike, x: ArrayLike | None = None, **kwargs: Any
    ) -> _ArtistList | Mappable:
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
