"""Errorbar and stem plotting methods for Plotato Axes."""

from __future__ import annotations

import sys
from typing import Any, TYPE_CHECKING, cast
from ._typing import (
    ArrayLike,
    DataContainer,
    DataKeyOrArray,
    LineStyleLike,
    NumericScalar,
)
import numpy as np
from ._axes_helpers import (
    _ArtistHandle,
    _coerce_single_color,
    _normalize_linestyle_and_dashes,
)
from .data import (
    extract_1d_values,
    extract_xy,
    to_numeric_or_categorical,
)
from .rc import rc

if TYPE_CHECKING:
    from .axes import Axes


def _parse_mpl_fmt(fmt: str) -> tuple[str | None, str | None, str | None]:
    """Resolve ``_parse_mpl_fmt`` via the ``_axes_1d`` facade so monkeypatching works."""
    return sys.modules[f"{__package__}._axes_1d"]._parse_mpl_fmt(fmt)


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes1DErrorbarMixin(_MixinBase):
    """Errorbar and stem plotting methods for Plotato Axes."""

    def errorbar(
        self,
        x: DataKeyOrArray,
        y: DataKeyOrArray,
        yerr: ArrayLike | NumericScalar | None = None,
        xerr: ArrayLike | NumericScalar | None = None,
        fmt: str = "",
        *,
        ecolor: str | None = None,
        elinewidth: float | None = None,
        capsize: float = 3.0,
        capthick: float | None = None,
        linestyle: LineStyleLike | None = None,
        ls: LineStyleLike | None = None,
        data: DataContainer | None = None,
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
        **extra_kwargs: object,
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
            err: object, n_pts: int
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
        return cast("Axes", self)

    def stem(
        self,
        *args: Any,
        data: DataContainer | None = None,
        x: DataKeyOrArray | None = None,
        y: DataKeyOrArray | None = None,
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
        return cast("Axes", self)

    def stemx(
        self,
        y: ArrayLike,
        x: ArrayLike | None = None,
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
            return cast("Axes", self)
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
        return cast("Axes", self)
