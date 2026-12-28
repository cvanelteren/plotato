"""Spans, area charts, `fill_betweenx`, `bar_label`, `broken_barh`, and `fill` methods."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING, cast
from ._typing import NumericScalar
from ._typing import ArrayLike, CycleLike, GuidePlacement
import numpy as np
from . import data as _mp_data
from . import plot_types as _plot_types
from ._axes_helpers import (
    Mappable,
    _coerce_single_color,
)
from .colors import Cycle, rgba_to_hex
from .data import (
    to_numeric_or_categorical,
)
from .rc import rc

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesBarsSpansMixin(_MixinBase):
    """Spans, area charts, `fill_betweenx`, `bar_label`, `broken_barh`, and `fill` methods."""

    def axhspan(
        self,
        ymin: NumericScalar | ArrayLike,
        ymax: NumericScalar | ArrayLike,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        color: str | None = None,
        facecolor: str | None = None,
        fc: str | None = None,
        alpha: float = 0.25,
        edgecolor: str | None = None,
        ec: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        label: str | None = None,
        hatch: str | None = None,
        zorder: int | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: object,
    ) -> Axes:
        r"""Add a horizontal shaded reference band across ``[ymin, ymax]``.

        Draws a semi-transparent horizontal span covering data y-values from
        ``ymin`` to ``ymax`` and normalized axes x-fraction ``[xmin, xmax]``.

        Parameters
        ----------
        ymin : float or datetime-like
            Lower vertical boundary of the shaded band in data coordinates.
        ymax : float or datetime-like
            Upper vertical boundary of the shaded band in data coordinates.
        xmin : float, default 0.0
            Left extent in normalized axes coordinates ``[0, 1]``.
        xmax : float, default 1.0
            Right extent in normalized axes coordinates ``[0, 1]``.
        color : str or None, optional
            Fill color string (used when ``facecolor`` and ``fc`` are ``None``).
        facecolor : str or None, optional
            Explicit fill color overriding ``color``.
        fc : str or None, optional
            Short alias for ``facecolor``.
        alpha : float, default 0.25
            Fill opacity in ``[0, 1]``.
        edgecolor : str or None, optional
            Border outline color (overridden by ``ec``).
        ec : str or None, optional
            Short alias for ``edgecolor``.
        linewidth : float or None, optional
            Border outline width in points (overridden by ``lw``).
        lw : float or None, optional
            Short alias for ``linewidth``.
        label : str or None, optional
            Legend label for the shaded reference band.
        hatch : str or None, optional
            Hatching pattern string applied to the span interior.
        zorder : int or None, optional
            Drawing order relative to other artists.
        clip_on : bool or None, optional
            Optional clipping flag for Matplotlib API compatibility.
        **extra_kwargs : Any
            Additional styling keyword arguments forwarded to span rendering.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 24.0, 100)
        >>> temp = 21.5 + 2.8 * np.sin(0.4 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.axhspan(20.0, 23.0, color="#10b981", alpha=0.22, label="Target band")
        >>> ax.plot(t, temp, color="#0f172a", linewidth=1.8, label="Sensor")
        >>> ax.format(xlabel="Time ($t$, h)", ylabel="Temperature ($T$, C)")
        >>> ax.legend(loc="ur")
        >>> fig.save("axhspan_target_band.svg")
        """
        if _mp_data.is_datetime_scalar(ymin) or _mp_data.is_datetime_scalar(ymax):
            self._is_datetime_y = True
        eff_col = (
            color if color is not None else (facecolor if facecolor is not None else fc)
        )
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lw = linewidth if linewidth is not None else lw
        if eff_lw is not None and float(eff_lw) <= 0.0:
            eff_ec = "none"
        self._handle.add_hspan(
            self._id,
            _mp_data.coerce_coord_scalar(ymin),
            _mp_data.coerce_coord_scalar(ymax),
            xmin_frac=float(xmin),
            xmax_frac=float(xmax),
            color=_coerce_single_color(eff_col),
            alpha=float(alpha),
            edgecolor=_coerce_single_color(eff_ec),
            linewidth=None if eff_lw is None else float(eff_lw),
            label=label,
            hatch=hatch,
            zorder=None if zorder is None else int(round(float(zorder))),
        )
        return cast("Axes", self)

    def axvspan(
        self,
        xmin: NumericScalar | ArrayLike,
        xmax: NumericScalar | ArrayLike,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        color: str | None = None,
        facecolor: str | None = None,
        fc: str | None = None,
        alpha: float = 0.25,
        edgecolor: str | None = None,
        ec: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        label: str | None = None,
        hatch: str | None = None,
        zorder: int | None = None,
        clip_on: bool | None = None,
        **extra_kwargs: object,
    ) -> Axes:
        r"""Add a vertical shaded reference band across ``[xmin, xmax]``.

        Draws a semi-transparent vertical span covering data x-values from
        ``xmin`` to ``xmax`` and normalized axes y-fraction ``[ymin, ymax]``.

        Parameters
        ----------
        xmin : float or datetime-like
            Left horizontal boundary of the shaded band in data coordinates.
        xmax : float or datetime-like
            Right horizontal boundary of the shaded band in data coordinates.
        ymin : float, default 0.0
            Bottom extent in normalized axes coordinates ``[0, 1]``.
        ymax : float, default 1.0
            Top extent in normalized axes coordinates ``[0, 1]``.
        color : str or None, optional
            Fill color string (used when ``facecolor`` and ``fc`` are ``None``).
        facecolor : str or None, optional
            Explicit fill color overriding ``color``.
        fc : str or None, optional
            Short alias for ``facecolor``.
        alpha : float, default 0.25
            Fill opacity in ``[0, 1]``.
        edgecolor : str or None, optional
            Border outline color (overridden by ``ec``).
        ec : str or None, optional
            Short alias for ``edgecolor``.
        linewidth : float or None, optional
            Border outline width in points (overridden by ``lw``).
        lw : float or None, optional
            Short alias for ``linewidth``.
        label : str or None, optional
            Legend label for the shaded time/domain window.
        hatch : str or None, optional
            Hatching pattern string applied to the span interior.
        zorder : int or None, optional
            Drawing order relative to other artists.
        clip_on : bool or None, optional
            Optional clipping flag for Matplotlib API compatibility.
        **extra_kwargs : Any
            Additional styling keyword arguments forwarded to span rendering.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 12.0, 120)
        >>> signal = 1.0 + 1.8 * np.exp(-0.5 * ((t - 5.5) / 1.1) ** 2)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.axvspan(4.0, 7.0, color="#f59e0b", alpha=0.22, label="Stimulus window")
        >>> ax.plot(t, signal, color="#1e3a8a", linewidth=1.8, label="Response")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Fluorescence ($\\Delta F/F$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("axvspan_stimulus_window.svg")
        """
        if _mp_data.is_datetime_scalar(xmin) or _mp_data.is_datetime_scalar(xmax):
            self._is_datetime_x = True
        eff_col = (
            color if color is not None else (facecolor if facecolor is not None else fc)
        )
        eff_ec = edgecolor if edgecolor is not None else ec
        eff_lw = linewidth if linewidth is not None else lw
        if eff_lw is not None and float(eff_lw) <= 0.0:
            eff_ec = "none"
        self._handle.add_vspan(
            self._id,
            _mp_data.coerce_coord_scalar(xmin),
            _mp_data.coerce_coord_scalar(xmax),
            ymin_frac=float(ymin),
            ymax_frac=float(ymax),
            color=_coerce_single_color(eff_col),
            alpha=float(alpha),
            edgecolor=_coerce_single_color(eff_ec),
            linewidth=None if eff_lw is None else float(eff_lw),
            label=label,
            hatch=hatch,
            zorder=None if zorder is None else int(round(float(zorder))),
        )
        return cast("Axes", self)

    def area(
        self,
        x: ArrayLike,
        y: ArrayLike | None = None,
        y2: NumericScalar | ArrayLike = 0.0,
        **kwargs: Any,
    ) -> Any:
        r"""Draw a vertical filled area plot between ``(x, y)`` and baseline ``y2``.

        Delegates to :func:`plotato.plot_types.area` with support for single
        1D series, multi-series 2D arrays/DataFrames, cumulative stacking,
        ``where`` masks, and ``negpos`` sign coloring.

        Parameters
        ----------
        x : array-like or 2D array or DataFrame
            1D x-coordinates (or y-values directly when ``y`` is ``None``).
        y : array-like, 2D array, mapping, or DataFrame, optional
            Upper curve values (1D, 2D, mapping, or DataFrame); when ``None``,
            ``x`` is used as ``y`` against integer indices.
        y2 : float or array-like, default 0.0
            Lower baseline scalar or 1D array broadcastable to ``x``.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.plot_types.area`,
            such as ``color``, ``colors``, ``alpha``, ``stacked``, ``negpos``,
            ``poscolor``, ``negcolor``, ``where``, ``line``, ``legend``.

        Returns
        -------
        Axes or list of LegendEntry
            Returns ``self`` for single-series calls or legend handles for
            multi-series fills.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 6.0, 100)
        >>> flux = np.exp(-0.35 * t) * np.cos(1.8 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.area(t, flux, y2=0.0, negpos=True, poscolor="#dc2626", negcolor="#2563eb", alpha=0.4)
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Heat flux ($q$, W/m$^2$)")
        >>> fig.save("ax_area_flux.svg")
        """
        if "stack" in kwargs and "stacked" not in kwargs:
            kwargs["stacked"] = kwargs.pop("stack")
        kwargs.pop("lw", None)
        kwargs.pop("linewidth", None)
        legend = kwargs.pop("legend", None)
        legend_kw = kwargs.pop("legend_kw", None)
        colorbar = kwargs.pop("colorbar", None)
        colorbar_kw = kwargs.pop("colorbar_kw", None)
        if y is None:
            y = x
            y_probe = np.asarray(y)
            x = np.arange(
                y_probe.shape[0] if y_probe.ndim >= 1 else 1, dtype=np.float64
            )
        if TYPE_CHECKING:
            self = cast("Axes", self)
        res = _plot_types.area(self, x, y, y2=y2, **kwargs)
        if legend is not None or colorbar is not None:
            self._maybe_add_guides(
                res if isinstance(res, Mappable) else None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
        return res

    def areax(
        self,
        y: ArrayLike,
        x: ArrayLike | None = None,
        x2: NumericScalar | ArrayLike = 0.0,
        **kwargs: Any,
    ) -> object:
        r"""Draw a horizontal filled area plot between ``(x, y)`` and baseline ``x2``.

        Delegates to :func:`plotato.plot_types.areax` to fill horizontal bands
        along ``y``, supporting multi-series stacking, ``where`` masks, and
        ``negpos`` sign splitting.

        Parameters
        ----------
        y : array-like or 2D array or DataFrame
            1D y-coordinates (or x-values directly when ``x`` is ``None``).
        x : array-like, 2D array, mapping, or DataFrame, optional
            Horizontal curve values (1D, 2D, mapping, or DataFrame).
        x2 : float or array-like, default 0.0
            Horizontal reference baseline scalar or 1D array broadcastable to ``y``.
        **kwargs : Any
            Additional options forwarded to :func:`plotato.plot_types.areax`,
            such as ``color``, ``colors``, ``alpha``, ``stacked``, ``negpos``,
            ``poscolor``, ``negcolor``, ``where``, ``line``, ``legend``.

        Returns
        -------
        Axes or list of LegendEntry
            Returns ``self`` for single-series calls or legend handles for
            multi-series fills.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> depth = np.linspace(0.0, 100.0, 90)
        >>> current = 0.8 * np.cos(depth / 32.0) * np.exp(-depth / 75.0)
        >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.6)
        >>> ax.areax(depth, current, x2=0.0, negpos=True, poscolor="#0f766e", negcolor="#b45309")
        >>> ax.format(xlabel="Velocity ($u$, m/s)", ylabel="Depth ($z$, m)", yreverse=True)
        >>> fig.save("ax_areax_current.svg")
        """
        if "stack" in kwargs and "stacked" not in kwargs:
            kwargs["stacked"] = kwargs.pop("stack")
        kwargs.pop("lw", None)
        kwargs.pop("linewidth", None)
        legend = kwargs.pop("legend", None)
        legend_kw = kwargs.pop("legend_kw", None)
        colorbar = kwargs.pop("colorbar", None)
        colorbar_kw = kwargs.pop("colorbar_kw", None)
        if x is None:
            x = y
            x_probe = np.asarray(x)
            y = np.arange(
                x_probe.shape[0] if x_probe.ndim >= 1 else 1, dtype=np.float64
            )
        if TYPE_CHECKING:
            self = cast("Axes", self)
        res = _plot_types.areax(self, y, x, x2=x2, **kwargs)
        if legend is not None or colorbar is not None:
            self._maybe_add_guides(
                res if isinstance(res, Mappable) else None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
        return res

    def fill_betweenx(
        self,
        y: ArrayLike,
        x1: NumericScalar | ArrayLike | None = None,
        x2: NumericScalar | ArrayLike = 0.0,
        *,
        stack: bool = False,
        stacked: bool = False,
        cycle: CycleLike | None = None,
        cycle_kw: dict[str, object] | None = None,
        colorbar: GuidePlacement | None = None,
        colorbar_kw: dict[str, object] | None = None,
        legend: GuidePlacement | None = None,
        legend_kw: dict[str, object] | None = None,
        **kwargs: Any,
    ) -> Axes:
        r"""Fill the horizontal region between curves ``(x1, y)`` and ``(x2, y)``.

        Supports 1D curves, 2D stacked horizontal layers (``stack=True``),
        boolean ``where`` masks, ``negpos`` crossover coloring, and automatic
        legend/colorbar attachment.

        Parameters
        ----------
        y : 1D array-like
            Vertical y-coordinate array of length ``N`` along which the fill
            spans (or x1 values when ``x1`` is ``None``).
        x1 : array-like, 2D array, or None, optional
            First horizontal boundary curve(s) (1D or 2D array for stacking).
        x2 : float or array-like, default 0.0
            Second horizontal boundary curve (scalar or 1D array broadcastable
            to ``y``).
        stack : bool, default False
            If ``True``, cumulatively stack 2D ``x1`` series horizontally.
        stacked : bool, default False
            Alias for ``stack`` enabling cumulative horizontal stacking.
        cycle : str, sequence of str, or Cycle, optional
            Custom color cycle applied to multi-series horizontal fills.
        cycle_kw : dict of str to Any or None, optional
            Keyword arguments forwarded when building ``cycle``.
        colorbar : bool, str, or None, optional
            Optional colorbar directive forwarded to the axes guide helper.
        colorbar_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.colorbar()``.
        legend : bool, str, or None, optional
            If truthy (or location string like ``'lr'``), attach a legend.
        legend_kw : dict of str to Any or None, optional
            Keyword arguments forwarded to ``self.legend()``.
        **kwargs : Any
            Additional styling options forwarded to
            :func:`plotato.extra_plots.fill_betweenx` (such as ``where``,
            ``negpos``, ``poscolor``, ``negcolor``, ``color``, ``alpha``,
            ``edgecolor``, ``hatch``, ``label``).

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> z = np.linspace(0.0, 15.0, 80)
        >>> mean_rh = 65.0 - 2.6 * z
        >>> std_rh = 8.0 + 0.3 * z
        >>> fig, ax = plt.subplots(refwidth=3.2, refheight=3.6)
        >>> ax.fill_betweenx(z, mean_rh - std_rh, mean_rh + std_rh, color="#2563eb", alpha=0.28)
        >>> ax.plot(mean_rh, z, color="#1e3a8a", linewidth=1.8)
        >>> ax.format(xlabel="Relative humidity ($\\mathrm{RH}$, %)", ylabel="Altitude ($z$, km)")
        >>> fig.save("ax_fill_betweenx_rh.svg")
        """
        from . import extra_plots as _extra_plots

        eff_fc = kwargs.pop("facecolor", kwargs.pop("fc", None))
        if eff_fc is not None and "color" not in kwargs:
            if (
                isinstance(eff_fc, (tuple, list))
                and len(eff_fc) in (3, 4)
                and all(isinstance(v, (int, float, np.number)) for v in eff_fc)
            ):
                kwargs["color"] = rgba_to_hex(
                    tuple(float(v) for v in eff_fc[:3]), include_alpha=False
                )
                if len(eff_fc) == 4 and "alpha" not in kwargs:
                    kwargs["alpha"] = float(eff_fc[3])
            else:
                kwargs["color"] = eff_fc
        if kwargs.get("alpha") is None and "alpha" in kwargs:
            kwargs["alpha"] = 0.35

        raw_x1 = x1
        if raw_x1 is None:
            raw_x1 = y
            probe = np.asarray(raw_x1)
            n_y = probe.shape[0] if probe.ndim >= 1 else 1
            y = np.arange(n_y, dtype=np.float64)

        x1_probe = np.asarray(raw_x1)
        is_stacked = bool(stack or stacked)
        if x1_probe.ndim == 2:
            y_num, y_cats, y_dt = to_numeric_or_categorical(y)
            self._apply_auto_axis_types(None, y_cats, False, y_dt)
            x_2d = np.asarray(x1_probe, dtype=np.float64)
            mat = (
                x_2d
                if x_2d.shape[0] == y_num.size
                else (x_2d.T if x_2d.shape[1] == y_num.size else x_2d)
            )
            n_cols = mat.shape[1]
            call_colors = self._resolve_call_cycle(cycle, cycle_kw)
            colors_arg = kwargs.pop("colors", None)
            color_arg = kwargs.pop("color", None)
            if call_colors is None and colors_arg is not None:
                call_colors = (
                    [colors_arg]
                    if isinstance(colors_arg, str)
                    else [str(c) for c in colors_arg]
                )
            if call_colors is None and isinstance(color_arg, (list, tuple)):
                call_colors = [str(c) for c in color_arg]
            if call_colors is None:
                cyc = Cycle(rc["cycle"])
                call_colors = [cyc.color_at(i) for i in range(max(1, n_cols))]

            eff_label = kwargs.pop("labels", kwargs.pop("label", None))
            if isinstance(eff_label, (list, tuple)):
                col_labels = [str(l) if l is not None else None for l in eff_label]
            elif hasattr(raw_x1, "columns") and eff_label is None:
                col_labels = [str(c) for c in getattr(raw_x1, "columns")]
            else:
                col_labels = [
                    str(eff_label) if (eff_label is not None and i == 0) else None
                    for i in range(n_cols)
                ]

            if isinstance(x2, (int, float, np.floating, np.integer)):
                base = np.full(y_num.size, float(x2), dtype=np.float64)
            else:
                x2_num, _, _ = to_numeric_or_categorical(x2)
                base = np.broadcast_to(
                    np.asarray(x2_num, dtype=np.float64), (y_num.size,)
                ).copy()

            cum = base.copy()
            single_color = color_arg if isinstance(color_arg, str) else None
            for col_idx in range(n_cols):
                col_vals = mat[:, col_idx]
                if is_stacked:
                    x_low = cum.copy()
                    cum = cum + col_vals
                    x_high = cum.copy()
                else:
                    x_low = base
                    x_high = col_vals
                col_color = (
                    single_color
                    if single_color is not None
                    else call_colors[col_idx % len(call_colors)]
                )
                col_lbl = col_labels[col_idx] if col_idx < len(col_labels) else None
                _extra_plots.fill_betweenx(
                    cast("Axes", self),
                    y_num,
                    x_high,
                    x2=x_low,
                    color=col_color,
                    label=col_lbl,
                    **kwargs,
                )
            self._maybe_add_guides(
                None,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
                legend=legend,
                legend_kw=legend_kw,
            )
            return cast("Axes", self)

        if TYPE_CHECKING:
            self = cast("Axes", self)
        _extra_plots.fill_betweenx(self, y, raw_x1, x2=x2, **kwargs)
        self._maybe_add_guides(
            None,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            legend=legend,
            legend_kw=legend_kw,
        )
        return cast("Axes", self)

    def bar_label(self, xs: ArrayLike, heights: ArrayLike, **kwargs: Any) -> Axes:
        r"""Annotate formatted numeric heights/values just outside vertical or horizontal bars.

        Convenience method delegating to :func:`plotato.extra_plots.bar_label`.

        Parameters
        ----------
        xs : 1D array-like
            Bar center positions along the category axis (x for vertical bars,
            y for horizontal bars).
        heights : 1D array-like
            Bar lengths/heights corresponding to each coordinate in ``xs``.
        **kwargs : Any
            Additional options forwarded to
            :func:`plotato.extra_plots.bar_label`, including ``fmt``,
            ``padding``, ``fontsize``, ``color``, and ``horizontal``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> pos = np.arange(4, dtype=float)
        >>> vals = np.array([18.4, 24.9, 31.2, 27.6])
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.6)
        >>> ax.bar(pos, vals, color="#0f766e")
        >>> ax.bar_label(pos, vals, fmt="{:.1f}%", fontsize=8.0)
        >>> ax.format(xticks=pos, xticklabels=["Q1", "Q2", "Q3", "Q4"], ylabel="Yield ($Y$, %)")
        >>> fig.save("ax_bar_label_yield.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.bar_label(self, xs, heights, **kwargs)

    def broken_barh(self, xranges: Any, yrange: Any, **kwargs: Any) -> Axes:
        r"""Draw a horizontal sequence of disjoint rectangular interval bars.

        Convenience method delegating to :func:`plotato.extra_plots.broken_barh`.

        Parameters
        ----------
        xranges : sequence of tuple of (float, float)
            Sequence of ``(x_start, x_width)`` pairs specifying each horizontal
            bar's start coordinate and positive extent.
        yrange : tuple of (float, float)
            Two-tuple ``(y_bottom, y_height)`` shared by all intervals in the
            row.
        **kwargs : Any
            Additional options forwarded to
            :func:`plotato.extra_plots.broken_barh`, such as ``facecolors``,
            ``color``, ``edgecolor``, ``alpha``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.4)
        >>> ax.broken_barh([(0.0, 4.0), (6.5, 3.5)], (0.5, 0.7), facecolors="#0f766e", label="Run")
        >>> ax.broken_barh([(4.0, 2.5), (10.0, 2.0)], (0.5, 0.7), facecolors="#d97706", label="Idle")
        >>> ax.format(xlabel="Wall time ($t$, min)", yticks=[0.85], yticklabels=["GPU-0"])
        >>> ax.legend(loc="ur")
        >>> fig.save("ax_broken_barh_gpu.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.broken_barh(self, xranges, yrange, **kwargs)

    def fill(self, *args: Any, **kwargs: Any) -> Axes:
        r"""Plot one or more filled polygons from positional vertex sequences.

        Accepts Matplotlib-style ``(x, y[, color], ...)`` groups (or ternary
        ``(t, l, r[, color])`` coordinates when drawn on ternary axes) and
        delegates rendering to :func:`plotato.extra_plots.fill`.

        Parameters
        ----------
        *args : Any
            Repeating positional vertex groups ``(x, y)`` or ``(x, y, color)``
            (or ``(t, l, r)`` on ternary axes) specifying polygon vertices as
            1D arrays of equal length (>= 3).
        **kwargs : Any
            Polygon styling keyword arguments forwarded to
            :func:`plotato.extra_plots.fill`, such as ``color``, ``edgecolor``,
            ``linewidth``, ``alpha``, ``hatch``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> theta = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=3.4)
        >>> ax.fill(np.cos(theta), np.sin(theta), "#0f766e", alpha=0.5, edgecolor="#0f172a")
        >>> ax.format(xlabel="Position ($x$)", ylabel="Position ($y$)", aspect="equal")
        >>> fig.save("ax_fill_hexagon.svg")
        """
        from . import extra_plots as _extra_plots

        if self._is_ternary and len(args) >= 3 and not isinstance(args[2], str):
            tx, ty = self._project_ternary(args[0], args[1], args[2])
            args = (tx, ty, *args[3:])
        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.fill(self, *args, **kwargs)
