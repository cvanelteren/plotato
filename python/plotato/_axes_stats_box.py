"""Box plot and violin plot methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TYPE_CHECKING, cast
from collections.abc import Sequence
from ._typing import (
    AlphaLike,
    ArrayLike,
    ColorLike,
    ColorSequence,
    CycleLike,
    DataContainer,
    DataKeyOrArray,
)
import numpy as np
from ._axes_helpers import (
    _ArtistList,
)
from ._typing import Unpack, ViolinPlotExtraKwargs, ViolinSide
from .data import (
    is_sequence_of_sequences,
)

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesStatsBoxMixin(_MixinBase):
    """Box plot and violin plot methods for Plotato Axes."""

    def boxplot(
        self,
        x: DataKeyOrArray | None = None,
        positions: DataKeyOrArray | None = None,
        widths: float | Sequence[float] | ArrayLike | None = None,
        vert: bool = True,
        *,
        width: float | Sequence[float] | ArrayLike | None = None,
        horizontal: bool | None = None,
        showfliers: bool = True,
        show_fliers: bool | None = None,
        showmeans: bool = False,
        show_means: bool | None = None,
        means: bool = False,
        mean: bool = False,
        medians: bool = False,
        median: bool = False,
        fill: bool | None = None,
        fillalpha: AlphaLike | None = None,
        data: DataContainer | None = None,
        y: DataKeyOrArray | None = None,
        hue: DataKeyOrArray | None = None,
        by: DataKeyOrArray | None = None,
        color: ColorLike | ColorSequence | None = None,
        fillcolor: object = None,
        facecolor: ColorLike | ColorSequence | None = None,
        fc: ColorLike | ColorSequence | None = None,
        edgecolor: str | None = None,
        alpha: AlphaLike = 0.8,
        label: str | None = None,
        labels: list[str] | None = None,
        zorder: int | None = None,
        hatch: str | Sequence[str] | None = None,
        hatches: str | Sequence[str] | None = None,
        lw: float | None = None,
        linewidth: float | None = None,
        boxlw: object = None,
        notch: bool = False,
        whis: object = None,
        barstds: bool | float | Sequence[float] | None = None,
        boxstds: bool | float | Sequence[float] | None = None,
        shadestds: bool | float | Sequence[float] | None = None,
        whiskerprops: Mapping[str, object] | None = None,
        boxprops: Mapping[str, object] | None = None,
        medianprops: Mapping[str, object] | None = None,
        meanprops: Mapping[str, object] | None = None,
        cycle: CycleLike | None = None,
        cycle_kw: dict[str, object] | None = None,
        **extra_kwargs: object,
    ) -> _ArtistList:
        r"""Draw a box-and-whisker plot with quartile boxes, whiskers, and optional outliers.

        Summarizes one or more distributions via median, interquartile range
        (Q1-Q3), whiskers, optional flier points, and optional mean indicators,
        with full support for DataFrame ``data``/``hue``/``by`` grouping.

        Parameters
        ----------
        x : 1D/2D array-like, sequence of 1D arrays, mapping, str, or None, optional
            Distribution sample values (1D array, list of 1D arrays, 2D columns,
            dict of arrays, or DataFrame column name when ``data`` is given).
        positions : sequence of float or None, optional
            Center coordinates along the category axis for each box.
        widths : float, sequence of float, or None, optional
            Scalar or per-box widths in category-axis units (overridden by
            ``width`` when set).
        vert : bool, default True
            Draw vertical boxes when ``True`` or horizontal boxes when ``False``.
        width : float, sequence of float, or None, optional
            Alias overriding ``widths`` for scalar or per-box widths in
            category units.
        horizontal : bool or None, optional
            Explicit boolean orientation flag overriding ``vert`` when provided.
        showfliers : bool, default True
            Whether to plot outlier points beyond the whiskers.
        show_fliers : bool or None, optional
            Snake-case alias overriding ``showfliers`` when set.
        showmeans : bool, default False
            Whether to overlay group mean markers inside each box.
        show_means : bool or None, optional
            Snake-case alias overriding ``showmeans`` when set.
        means : bool, default False
            UltraPlot alias enabling mean markers (equivalent to ``showmeans``).
        mean : bool, default False
            Singular alias enabling mean markers.
        medians : bool, default False
            Reserved UltraPlot compatibility flag for median emphasis.
        median : bool, default False
            Singular alias for ``medians``.
        fill : bool or None, optional
            Whether to fill box interiors with color (``False`` draws hollow
            outlines).
        fillalpha : float or None, optional
            Alias overriding box interior opacity ``alpha`` when set.
        data : DataFrame or mapping of str to array-like, optional
            Tabular container from which ``x``, ``y``, ``hue``, and ``by``
            columns are extracted.
        y : str or array-like or None, optional
            Value column name or array when passing DataFrame ``data`` and
            category column ``x``.
        hue : str or array-like or None, optional
            Grouping variable producing dodged color-coded sub-boxes per
            category.
        by : str or array-like or None, optional
            Alias for ``hue`` specifying the categorical grouping variable.
        color : str, sequence of str, or Cycle, optional
            Fill color or per-box/per-group color palette.
        fillcolor : str, sequence of str, or None, optional
            Explicit box interior fill color(s) overriding ``color``.
        facecolor : str, sequence of str, or None, optional
            Matplotlib-compatible alias for ``fillcolor`` specifying fill color(s).
        fc : str, sequence of str, or None, optional
            Short alias for ``facecolor`` specifying box fill color(s).
        edgecolor : str or None, optional
            Stroke color for box borders, whiskers, and caps.
        alpha : float or sequence of float, default 0.8
            Box fill opacity in ``[0, 1]`` (scalar float or per-box sequence).
        label : str or None, optional
            Legend label for the boxplot series.
        labels : list of str or None, optional
            Category tick labels displayed along the category axis.
        zorder : int or None, optional
            Drawing order relative to other artists.
        hatch : str or sequence of str or None, optional
            Hatching pattern applied to box interiors.
        hatches : sequence of str or None, optional
            Per-box hatching sequence overriding ``hatch``.
        lw : float or None, optional
            Short alias for box outline stroke width in points.
        linewidth : float or None, optional
            Box outline stroke width in points.
        boxlw : float or None, optional
            Explicit stroke width in points specifically for box outlines.
        notch : bool, default False
            Matplotlib compatibility flag for notched median boxes.
        whis : float, tuple of (float, float), or None, optional
            Whisker reach specification (e.g. ``1.5`` IQR multiplier or
            percentile bounds).
        barstds : bool, float, or tuple, optional
            UltraPlot statistical summary flag for standard-deviation error bars.
        boxstds : bool, float, or tuple, optional
            UltraPlot statistical summary flag for standard-deviation boxes.
        shadestds : bool, float, or tuple, optional
            UltraPlot statistical summary flag for shaded standard-deviation bands.
        whiskerprops : mapping of str to Any or None, optional
            Style overrides (such as ``color``, ``linewidth``) for whiskers.
        boxprops : mapping of str to Any or None, optional
            Style overrides for the quartile box patches.
        medianprops : mapping of str to Any or None, optional
            Style overrides for the median indicator line.
        meanprops : mapping of str to Any or None, optional
            Style overrides for optional mean markers.
        cycle : str, sequence of str, or Cycle, optional
            Custom color cycle applied across boxes or ``hue`` groups.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing ``cycle``.
        **extra_kwargs : Any
            Additional keyword arguments forwarded to the boxplot renderer.

        Returns
        -------
        _ArtistList
            List-like handle container for the drawn boxplot series.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(3)
        >>> cohorts = [rng.normal(mu, sd, size=80) for mu, sd in [(5.2, 0.8), (6.4, 1.1), (5.9, 0.7)]]
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.8)
        >>> ax.boxplot(cohorts, labels=["Wild-type", "Mutant A", "Mutant B"], showmeans=True)
        >>> ax.format(ylabel="Expression ($\\log_2$ TPM)", title="Gene Expression Distribution")
        >>> fig.save("boxplot_expression.svg")
        """
        # Detect UltraPlot (coords, datas) positional order
        if (
            data is None
            and y is None
            and x is not None
            and positions is not None
            and (
                (
                    isinstance(positions, np.ndarray)
                    and (positions.dtype == object or positions.ndim == 2)
                )
                or is_sequence_of_sequences(positions)
            )
        ):
            x, positions = positions, x

        w = width if width is not None else (widths if widths is not None else 0.5)
        horiz = bool(horizontal) if horizontal is not None else (not bool(vert))
        sf = show_fliers if show_fliers is not None else showfliers
        sm = bool(
            show_means if show_means is not None else (showmeans or means or mean)
        )
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        eff_hatch = hatch if hatch is not None else hatches
        eff_color = (
            color
            if color is not None
            else (
                fillcolor
                if fillcolor is not None
                else (facecolor if facecolor is not None else fc)
            )
        )
        eff_fill = (
            bool(fill)
            if fill is not None
            else (
                eff_color is not None
                or call_colors is not None
                or hue is not None
                or by is not None
            )
        )
        if not eff_fill and eff_color is None:
            eff_color = "#FFFFFF"
            eff_alpha: object = 1.0
        else:
            eff_alpha = fillalpha if fillalpha is not None else alpha

        if y is not None:
            dataset = None
            x_col = x
            y_col = y
        elif data is not None and isinstance(x, str):
            dataset = None
            x_col = None
            y_col = x
        else:
            dataset = x if data is None else None
            x_col = None
            y_col = None

        return self._dist_plot_impl(
            kind="box",
            dataset=dataset,
            positions=positions,
            width=w,
            horizontal=horiz,
            data=data,
            x=x_col,
            y=y_col,
            hue=hue,
            by=by,
            color=eff_color,
            edgecolor=edgecolor,
            alpha=eff_alpha,
            label=label,
            labels=labels,
            zorder=zorder,
            extra_kwargs={
                "show_fliers": bool(sf),
                "show_means": bool(sm),
                "hatch": eff_hatch,
                "_cycle_items": bool(eff_fill),
                "_auto_width": (width is None and widths is None),
            },
            call_colors=call_colors,
        )

    box = boxplot

    def boxh(
        self, data: ArrayLike | DataContainer | None = None, *args: Any, **kwargs: Any
    ) -> _ArtistList:
        r"""Draw a horizontal box-and-whisker plot (wrapper for ``boxplot(..., vert=False)``).

        Parameters
        ----------
        data : 1D/2D array-like, sequence of 1D arrays, DataFrame, or None, optional
            Sample distributions to plot horizontally, or a DataFrame when
            paired with ``x=``/``y=`` column names.
        *args : Any
            Additional positional arguments forwarded to :meth:`boxplot`.
        **kwargs : Any
            Keyword arguments forwarded to :meth:`boxplot` (such as ``labels``,
            ``positions``, ``showfliers``, ``showmeans``, ``hue``, ``color``).

        Returns
        -------
        _ArtistList
            List-like handle container for the drawn horizontal boxplot series.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(14)
        >>> samples = [rng.normal(22.0, 2.5, 60), rng.normal(28.5, 3.1, 60), rng.normal(25.0, 2.0, 60)]
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.boxh(samples, labels=["Batch 1", "Batch 2", "Batch 3"], showmeans=True)
        >>> ax.format(xlabel="Tensile strength ($\\sigma_u$, MPa)")
        >>> fig.save("boxh_tensile_strength.svg")
        """
        kwargs.pop("vert", None)
        kwargs.pop("horizontal", None)
        if "x" in kwargs or "y" in kwargs:
            return self.boxplot(
                *args, data=cast("DataContainer | None", data), vert=False, **kwargs
            )
        return self.boxplot(
            cast("DataKeyOrArray | None", data), *args, vert=False, **kwargs
        )

    boxploth = boxh

    def violinplot(
        self,
        dataset: ArrayLike | DataContainer | None = None,
        positions: DataKeyOrArray | None = None,
        widths: float | None = None,
        vert: bool = True,
        *,
        width: float | None = None,
        horizontal: bool | None = None,
        side: ViolinSide = "both",
        split: bool = False,
        showmedians: bool = True,
        show_median: bool | None = None,
        show_box: bool = True,
        means: bool = False,
        mean: bool = False,
        medians: bool | None = None,
        median: bool | None = None,
        barstds: bool | float | Sequence[float] | None = None,
        boxstds: bool | float | Sequence[float] | None = None,
        shadestds: bool | float | Sequence[float] | None = None,
        whiskerprops: Mapping[str, object] | None = None,
        boxprops: Mapping[str, object] | None = None,
        medianprops: Mapping[str, object] | None = None,
        meanprops: Mapping[str, object] | None = None,
        hatch: str | Sequence[str] | None = None,
        hatches: str | Sequence[str] | None = None,
        fillalpha: AlphaLike | None = None,
        lw: float | None = None,
        linewidth: float | None = None,
        data: DataContainer | None = None,
        x: DataKeyOrArray | None = None,
        y: DataKeyOrArray | None = None,
        hue: DataKeyOrArray | None = None,
        by: DataKeyOrArray | None = None,
        color: ColorLike | ColorSequence | None = None,
        fillcolor: object = None,
        facecolor: ColorLike | ColorSequence | None = None,
        fc: ColorLike | ColorSequence | None = None,
        edgecolor: str | None = None,
        alpha: AlphaLike = 0.75,
        label: str | None = None,
        labels: list[str] | None = None,
        zorder: int | None = None,
        cycle: CycleLike | None = None,
        cycle_kw: dict[str, object] | None = None,
        **extra_kwargs: Unpack[ViolinPlotExtraKwargs],
    ) -> _ArtistList:
        r"""Draw a KDE violin plot with optional half/split violins and inner quartile boxes.

        Estimates smooth kernel density envelopes for each distribution and
        overlays optional inner interquartile boxes, median ticks, and mean
        markers. Supports split opposing half-violins when grouping two ``hue``
        levels.

        Parameters
        ----------
        dataset : 1D/2D array-like, sequence of 1D arrays, mapping, or None, optional
            Sample distributions to plot (1D array, sequence of 1D arrays, 2D
            columns, or dict of arrays; optional when ``data`` is passed).
        positions : sequence of float or None, optional
            Center coordinates along the category axis for each violin.
        widths : float or None, optional
            Violin maximum width in category-axis units (overridden by
            ``width`` when set).
        vert : bool, default True
            Draw vertical violins when ``True`` or horizontal violins when
            ``False``.
        width : float or None, optional
            Explicit violin width overriding ``widths``.
        horizontal : bool or None, optional
            Explicit boolean orientation flag overriding ``vert`` when set.
        side : {'both', 'low', 'high'}, default 'both'
            Draw full symmetric violins (``'both'``) or half-violins on the
            lower or upper side of each axis position.
        split : bool, default False
            If ``True`` and ``hue`` has two levels, render the two groups as
            opposing halves of a shared violin.
        showmedians : bool, default True
            Whether to draw median markers inside each violin.
        show_median : bool or None, optional
            Snake-case alias overriding ``showmedians``.
        show_box : bool, default True
            Whether to render a slim inner interquartile box and whiskers
            inside each violin.
        means : bool, default False
            UltraPlot alias enabling mean markers inside each violin.
        mean : bool, default False
            Singular alias for ``means``.
        medians : bool or None, optional
            UltraPlot alias overriding ``showmedians`` when set.
        median : bool or None, optional
            Singular alias for ``medians``.
        barstds : bool, float, or tuple, optional
            UltraPlot summary flag for standard-deviation error bars.
        boxstds : bool, float, or tuple, optional
            UltraPlot summary flag for standard-deviation boxes.
        shadestds : bool, float, or tuple, optional
            UltraPlot summary flag for shaded standard-deviation bands.
        whiskerprops : mapping of str to Any or None, optional
            Style overrides for inner box whiskers.
        boxprops : mapping of str to Any or None, optional
            Style overrides for inner quartile boxes.
        medianprops : mapping of str to Any or None, optional
            Style overrides for median markers.
        meanprops : mapping of str to Any or None, optional
            Style overrides for mean markers.
        hatch : str or sequence of str or None, optional
            Hatching pattern applied to violin fills.
        hatches : sequence of str or None, optional
            Per-violin hatching sequence overriding ``hatch``.
        fillalpha : float or None, optional
            Alias overriding violin interior fill opacity ``alpha``.
        lw : float or None, optional
            Short alias for violin outline stroke width in points.
        linewidth : float or None, optional
            Violin outline stroke width in points.
        data : DataFrame or mapping of str to array-like, optional
            Tabular container from which ``x``, ``y``, ``hue``, and ``by``
            columns are resolved.
        x : str or array-like or None, optional
            Category column name or array when using ``data``.
        y : str or array-like or None, optional
            Value column name or array when using ``data``.
        hue : str or array-like or None, optional
            Grouping variable for dodged or ``split=True`` color-coded violins.
        by : str or array-like or None, optional
            Alias for ``hue`` specifying the grouping variable.
        color : str, sequence of str, or Cycle, optional
            Fill color or per-violin/per-group color palette.
        fillcolor : str, sequence of str, or None, optional
            Explicit fill color(s) overriding ``color``.
        facecolor : str, sequence of str, or None, optional
            Matplotlib-compatible alias for ``fillcolor`` specifying fill color(s).
        fc : str, sequence of str, or None, optional
            Short alias for ``facecolor`` specifying violin fill color(s).
        edgecolor : str or None, optional
            Stroke color for violin outlines and inner boxes.
        alpha : float or sequence of float, default 0.75
            Violin fill opacity in ``[0, 1]`` (scalar float or per-violin sequence).
        label : str or None, optional
            Legend label for the violin series.
        labels : list of str or None, optional
            Category tick labels along the category axis.
        zorder : int or None, optional
            Drawing order relative to other artists.
        cycle : str, sequence of str, or Cycle, optional
            Custom color cycle applied across violins or ``hue`` groups.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when constructing ``cycle``.
        **extra_kwargs : Unpack[ViolinPlotExtraKwargs]
            Additional violin KDE and styling options.

        Returns
        -------
        _ArtistList
            List-like handle container for the drawn violin plot series.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(22)
        >>> g1 = rng.normal(4.0, 0.9, size=120)
        >>> g2 = np.concatenate([rng.normal(3.2, 0.5, 60), rng.normal(5.8, 0.6, 60)])
        >>> g3 = rng.normal(5.1, 1.0, size=120)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.8)
        >>> ax.violinplot([g1, g2, g3], labels=["Control", "Bimodal", "Treated"], showmedians=True)
        >>> ax.format(ylabel="Cell diameter ($d$, um)", title="Morphology Distributions")
        >>> fig.save("violinplot_morphology.svg")
        """
        if (
            data is None
            and y is None
            and dataset is not None
            and positions is not None
            and (
                (
                    isinstance(positions, np.ndarray)
                    and (positions.dtype == object or positions.ndim == 2)
                )
                or is_sequence_of_sequences(positions)
            )
        ):
            dataset, positions = positions, cast("DataKeyOrArray | None", dataset)

        w = width if width is not None else (widths if widths is not None else 0.7)
        horiz = bool(horizontal) if horizontal is not None else (not bool(vert))
        if medians is not None:
            smed = bool(medians)
        elif median is not None:
            smed = bool(median)
        elif show_median is not None:
            smed = bool(show_median)
        else:
            smed = bool(showmedians)
        call_colors = self._resolve_call_cycle(cycle, cycle_kw)
        eff_color = (
            color
            if color is not None
            else (
                fillcolor
                if fillcolor is not None
                else (facecolor if facecolor is not None else fc)
            )
        )
        eff_alpha = fillalpha if fillalpha is not None else alpha

        return self._dist_plot_impl(
            kind="violin",
            dataset=dataset,
            positions=positions,
            width=w,
            horizontal=horiz,
            data=data,
            x=x,
            y=y,
            hue=hue,
            by=by,
            color=eff_color,
            edgecolor=edgecolor,
            alpha=eff_alpha,
            label=label,
            labels=labels,
            zorder=zorder,
            extra_kwargs={
                "show_box": bool(show_box),
                "show_median": bool(smed),
                "side": str(side),
                "split": bool(split),
                "_auto_width": (width is None and widths is None),
            },
            call_colors=call_colors,
        )

    violin = violinplot

    def violinh(
        self, data: ArrayLike | DataContainer | None = None, *args: Any, **kwargs: Any
    ) -> _ArtistList:
        r"""Draw a horizontal KDE violin plot (wrapper for ``violinplot(..., vert=False)``).

        Parameters
        ----------
        data : 1D/2D array-like, sequence of 1D arrays, DataFrame, or None, optional
            Sample distributions to plot horizontally, or a DataFrame when
            paired with ``x=``/``y=`` column names.
        *args : Any
            Additional positional arguments forwarded to :meth:`violinplot`.
        **kwargs : Any
            Keyword arguments forwarded to :meth:`violinplot` (such as
            ``labels``, ``side``, ``split``, ``showmedians``, ``color``).

        Returns
        -------
        _ArtistList
            List-like handle container for the drawn horizontal violin series.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(29)
        >>> groups = [rng.normal(62.0, 5.0, 90), rng.normal(71.0, 6.2, 90)]
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.violinh(groups, labels=["Site A", "Site B"], showmedians=True)
        >>> ax.format(xlabel="Soil moisture ($\\theta_v$, %)")
        >>> fig.save("violinh_soil_moisture.svg")
        """
        kwargs.pop("vert", None)
        kwargs.pop("horizontal", None)
        if "x" in kwargs or "y" in kwargs:
            return self.violinplot(
                *args, data=cast("DataContainer | None", data), vert=False, **kwargs
            )
        return self.violinplot(data, *args, vert=False, **kwargs)

    violinploth = violinh
