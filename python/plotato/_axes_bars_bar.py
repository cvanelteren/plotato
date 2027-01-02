"""Public `bar` and `barh` plotting methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING
import numpy as np
from ._axes_helpers import (
    _ArtistList,
    _coerce_zorder,
    _to_float_array,
)
from ._typing import (
    AlphaLike,
    ArrayLike,
    ColorLike,
    ColorSequence,
    CycleLike,
    DataContainer,
    DataKeyOrArray,
    GuidePlacement,
    LabelLike,
    NumericScalar,
)

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesBarsBarMixin(_MixinBase):
    """Public `bar` and `barh` plotting methods for Plotato Axes."""

    def bar(
        self,
        x: DataKeyOrArray | None = None,
        height: DataKeyOrArray | NumericScalar | None = None,
        width: NumericScalar | ArrayLike = 0.8,
        bottom: NumericScalar | ArrayLike | None = None,
        *,
        y: DataKeyOrArray | None = None,
        yerr: ArrayLike | NumericScalar | None = None,
        ecolor: ColorLike = "#22252A",
        elinewidth: float = 1.25,
        data: DataContainer | None = None,
        hue: DataKeyOrArray | None = None,
        by: DataKeyOrArray | None = None,
        color: ColorLike | ColorSequence | None = None,
        fc: ColorLike | ColorSequence | None = None,
        facecolor: ColorLike | ColorSequence | None = None,
        edgecolor: ColorLike | ColorSequence | None = None,
        ec: ColorLike | ColorSequence | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: AlphaLike = 1.0,
        label: LabelLike | None = None,
        labels: Sequence[str] | None = None,
        tick_label: list[str] | None = None,
        zorder: float | None = None,
        hatch: str | Sequence[str] | None = None,
        hatches: Sequence[str] | None = None,
        stacked: bool = False,
        stack: bool = False,
        negpos: bool = False,
        negcolor: ColorLike | None = None,
        poscolor: ColorLike | None = None,
        absolute_width: bool | None = None,
        bar_labels: bool | str | Sequence[str] | None = None,
        bar_labels_kw: Mapping[str, object] | None = None,
        autoformat: bool = True,
        mean: bool = False,
        median: bool = False,
        means: bool = False,
        medians: bool = False,
        cycle: CycleLike | None = None,
        cycle_kw: dict[str, object] | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
        **extra_kwargs: object,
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
            Relative bar width as a fraction of the median x-step spacing when
            ``absolute_width`` is ``False``/``None`` (UltraPlot default), or raw
            data-unit width when ``absolute_width=True``, ``align='edge'``, or
            an array of per-bar widths is supplied.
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
                float(width)
                if (
                    isinstance(width, (int, float, np.floating, np.integer))
                    and float(width) != 0.8
                )
                else 0.4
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
                zorder=_coerce_zorder(zorder),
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
            eff_zorder = _coerce_zorder(zorder)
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
                zorder=(eff_zorder + 2) if eff_zorder is not None else 4,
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
            zorder=_coerce_zorder(zorder),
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
        *args: object,
        y: DataKeyOrArray | None = None,
        width: NumericScalar | ArrayLike | None = None,
        height: NumericScalar | ArrayLike | None = None,
        left: NumericScalar | ArrayLike | None = None,
        x: DataKeyOrArray | None = None,
        xerr: ArrayLike | NumericScalar | None = None,
        ecolor: str = "#22252A",
        elinewidth: float = 1.25,
        data: DataContainer | None = None,
        hue: DataKeyOrArray | None = None,
        by: DataKeyOrArray | None = None,
        color: ColorLike | ColorSequence | None = None,
        fc: ColorLike | ColorSequence | None = None,
        facecolor: ColorLike | ColorSequence | None = None,
        edgecolor: ColorLike | ColorSequence | None = None,
        ec: ColorLike | ColorSequence | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: AlphaLike = 1.0,
        label: LabelLike | None = None,
        labels: LabelLike | None = None,
        tick_label: list[str] | None = None,
        zorder: float | None = None,
        hatch: str | Sequence[str] | None = None,
        hatches: str | Sequence[str] | None = None,
        stacked: bool = False,
        stack: bool = False,
        negpos: bool = False,
        negcolor: str | None = None,
        poscolor: str | None = None,
        absolute_width: bool | None = None,
        bar_labels: object = None,
        bar_labels_kw: Mapping[str, object] | None = None,
        autoformat: bool = True,
        mean: bool = False,
        median: bool = False,
        means: bool = False,
        medians: bool = False,
        cycle: CycleLike | None = None,
        cycle_kw: dict[str, object] | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
        **extra_kwargs: object,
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
            zorder=_coerce_zorder(zorder),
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
