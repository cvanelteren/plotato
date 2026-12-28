"""Bode impedance and Arrhenius/Eyring kinetics plotting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast
from .._typing import ArrayLike, DataContainer

from ._common import (
    coerce_alpha as _coerce_alpha,
)
from ._common import (
    coerce_equal_1d as _coerce_equal_1d,
)
from ._common import (
    coerce_float as _coerce_float,
)
from ._common import (
    coerce_nonneg as _coerce_nonneg,
)
from ._common import (
    coerce_pos as _coerce_pos,
)
from ._common import (
    coerce_single_color_str as _coerce_color,
)
from ._common import (
    finish_axes_plot as _finish_axes_plot,
)
from ._common import (
    unwrap_axes as _resolve_axes,
)
from ._electrochem_common import (
    _REAL_1D_KW,
    ArrayLike1D,
    ArrayOrColumn,
    ArrheniusMode,
    ArrheniusResult,
    BodeResult,
    ColorLike,
    _coerce_1d,
    _coerce_impedance_arrays,
)

if TYPE_CHECKING:
    from ..axes import Axes
    from ..figure import AxesGrid, Figure


def bode(
    freqs: ArrayOrColumn,
    z: ArrayOrColumn,
    *,
    fig: Figure | None = None,
    axes: Sequence[Axes] | None = None,
    z_imag: ArrayOrColumn | None = None,
    data: DataContainer | None = None,
    color: ColorLike | None = None,
    linewidth: float | None = None,
    lw: float | None = None,
    marker: str = "o",
    markersize: float | None = None,
    ms: float | None = None,
    linestyle: str | None = None,
    ls: str | None = None,
    alpha: float = 0.95,
    label: str | None = None,
    negate_phase: bool = True,
    show_45deg_line: bool = False,
    show_grid: bool = True,
    impedance_unit: str = r"$\Omega$",
    zorder: int | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    hspace: float | str | Sequence[float | str] | None = None,
    title: str | None = None,
    legend: bool | str | None = None,
    legend_kw: Mapping[str, object] | None = None,
) -> BodeResult:
    r"""Plot a two-panel EIS Bode diagram (magnitude $|Z|$ and phase vs frequency $f$).

    Creates or populates a vertically stacked, shared-frequency-axis pair of
    axes displaying log-log impedance magnitude ``|Z|`` on top and semi-log
    phase angle (in degrees) on the bottom.

    Parameters
    ----------
    freqs : array-like or str
        1D positive excitation frequencies in hertz (Hz). Accepts a NumPy
        array, sequence, pandas/Polars Series, or a column name resolved
        against ``data``.
    z : array-like or str
        Complex impedance array ``Z = Z' + j Z''``, an ``(N, 2)`` real/imag
        array, or real impedance ``Z'`` paired with ``z_imag`` (or a column
        name in ``data``).
    fig : Figure or None, optional
        Existing Plotato :class:`Figure` to populate. When ``None`` and
        ``axes`` is not given, a new 2-row figure is created.
    axes : sequence of Axes or None, optional
        Explicit 2-element sequence ``(ax_mag, ax_phase)`` of pre-created axes.
        Overrides ``fig`` layout creation when provided.
    z_imag : array-like, str, or None, optional
        1D imaginary impedance component ``Z''`` matching ``freqs`` when ``z``
        contains only the real component ``Z'``.
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame, PyArrow Table, or
        column dict) used when ``freqs``, ``z``, or ``z_imag`` are column names.
    color : str or sequence of float, optional
        Line and marker color applied to both magnitude and phase traces.
    linewidth : float, optional
        Trace stroke width in points (default ``1.6``).
    lw : float, optional
        Short alias for ``linewidth``; takes precedence when provided.
    marker : str, default 'o'
        Marker glyph drawn at measured frequency samples.
    markersize : float, optional
        Marker size in points (default ``3.5``).
    ms : float, optional
        Short alias for ``markersize``; takes precedence when provided.
    linestyle : str, optional
        Line style string (default ``'-'``).
    ls : str, optional
        Short alias for ``linestyle``; takes precedence when provided.
    alpha : float, default 0.95
        Line and marker opacity in ``[0, 1]``.
    label : str, optional
        Legend label for this EIS series (added to the magnitude panel).
    negate_phase : bool, default True
        When ``True``, plot ``-phase`` (deg) so capacitive phase lags appear
        positive (standard electrochemistry Bode convention).
    show_45deg_line : bool, default False
        Whether to overlay a horizontal dashed reference line at 45 deg
        (characteristic of semi-infinite Warburg diffusion and RC corner
        frequencies).
    show_grid : bool, default True
        Whether to enable subtle major gridlines on both Bode panels.
    impedance_unit : str, default r'$\Omega$'
        Impedance unit string displayed on the magnitude y-axis.
    zorder : int, optional
        Drawing order for magnitude and phase traces.
    figsize : tuple of (float, float) or None, optional
        Figure ``(width, height)`` in inches when creating a new figure
        (defaults to ``(5.6, 5.2)``).
    dpi : float or None, optional
        Figure resolution in dots per inch when creating a new figure.
    theme : str or None, optional
        Optional Plotato theme name applied when creating a new figure.
    hspace : float, str, or None, optional
        Vertical spacing between the magnitude and phase subplots (in inches or
        Plotato unit string such as ``'0.2in'`` or ``'1.2em'``).
    title : str or None, optional
        Optional super-title placed above the two-panel Bode figure.
    legend : bool, str, or None, optional
        Optional legend placement on the magnitude panel.
    legend_kw : Mapping or None, optional
        Additional keyword arguments forwarded to the legend builder.

    Returns
    -------
    BodeResult
        Dataclass (also unpackable as ``fig, axs`` and accessible like a dict)
        containing ``fig``, ``ax_mag``, ``ax_phase``, ``axs``, ``frequencies``,
        ``magnitudes``, ``phase_deg``, ``min_magnitude``, ``max_magnitude``,
        ``peak_phase_deg``, and ``peak_frequency_hz``.

    Raises
    ------
    ValueError
        If ``freqs`` and ``z`` have different lengths or ``axes`` does not
        contain exactly 2 axes.
    TypeError
        If ``fig`` is neither a Plotato :class:`Figure` nor ``None``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import bode
    >>> freqs = np.logspace(5, -2, 60)
    >>> omega = 2.0 * np.pi * freqs
    >>> r_s, r_ct, c_dl = 12.0, 220.0, 1.5e-5
    >>> z = r_s + r_ct / (1.0 + 1j * omega * r_ct * c_dl)
    >>> res = bode(
    ...     freqs,
    ...     z,
    ...     show_45deg_line=True,
    ...     title="Randles Cell EIS Bode Response",
    ...     label="Fresh electrode",
    ... )
    >>> res.fig.save("eis_bode.svg")
    """
    from ..figure import Figure as PlotatoFigure
    from ..figure import subplots

    freq_arr = _coerce_1d(freqs, data=data, name="freqs")
    zr, zi = _coerce_impedance_arrays(z, z_imag, data=data, allow_real_only=True)
    if freq_arr.size != zr.size:
        raise ValueError(
            f"freqs and z must have equal length, got {freq_arr.size} and {zr.size}"
        )

    if axes is not None:
        if len(axes) != 2:
            raise ValueError(
                f"axes must contain exactly 2 Axes (ax_mag, ax_phase), got {len(axes)}"
            )
        ax_mag, ax_phase = axes[0], axes[1]
        out_fig = getattr(ax_mag, "_figure", fig)
        axs_container: AxesGrid | tuple[Axes, Axes] = (ax_mag, ax_phase)
    else:
        sub_kw: dict[str, Any] = {"sharex": True}
        for k, v in (("figsize", figsize), ("theme", theme), ("hspace", hspace)):
            if v is not None:
                sub_kw[k] = v
        if dpi is not None:
            sub_kw["dpi"] = float(dpi)
        if fig is None:
            sub_kw.setdefault("figsize", (5.6, 5.2))
            out_fig, axs = subplots(2, 1, **sub_kw)
        elif isinstance(fig, PlotatoFigure):
            out_fig = fig
            axs = (
                (fig._grid if fig._grid is not None else fig.subplotgrid)
                if len(fig._axes) == 2 and not getattr(fig, "_is_fresh_figure", False)
                else out_fig.subplots(2, 1, **sub_kw)
            )
        else:
            raise TypeError(
                f"fig must be a Plotato Figure or None, got {type(fig).__name__}"
            )
        ax_mag, ax_phase = axs[0], axs[1]
        axs_container = cast(Any, axs)

    mag_handle, mag_id = _resolve_axes(ax_mag)
    phase_handle, phase_id = _resolve_axes(ax_phase)
    shared_kw: dict[str, Any] = {
        "color": _coerce_color(color),
        "linewidth": _coerce_pos(
            lw if lw is not None else (1.6 if linewidth is None else linewidth),
            "linewidth",
        ),
        "marker": str(marker),
        "markersize": _coerce_nonneg(
            ms if ms is not None else (3.5 if markersize is None else markersize),
            "markersize",
        ),
        "linestyle": str(
            ls if ls is not None else ("-" if linestyle is None else linestyle)
        ),
        "alpha": _coerce_alpha(alpha),
        "label": str(label) if label is not None else None,
        "show_grid": bool(show_grid),
        "zorder": int(zorder) if zorder is not None else None,
    }
    mag_res: dict[str, Any] = mag_handle.add_bode_magnitude(
        mag_id, freq_arr, zr, zi, impedance_unit=str(impedance_unit), **shared_kw
    )
    phase_res: dict[str, Any] = phase_handle.add_bode_phase(
        phase_id,
        freq_arr,
        zr,
        zi,
        negate_phase=bool(negate_phase),
        show_45deg_line=bool(show_45deg_line),
        **shared_kw,
    )

    if title is not None and out_fig is not None:
        out_fig.format(suptitle=str(title))
    _finish_axes_plot(ax_mag, legend, legend_kw)

    return BodeResult(
        fig=cast(Any, out_fig),
        ax_mag=ax_mag,
        ax_phase=ax_phase,
        axs=axs_container,
        frequencies=[float(v) for v in mag_res["frequencies"]],
        magnitudes=[float(v) for v in mag_res["magnitudes"]],
        phase_deg=[float(v) for v in phase_res["phase_deg"]],
        min_magnitude=mag_res["min_magnitude"],
        max_magnitude=mag_res["max_magnitude"],
        peak_phase_deg=phase_res["peak_phase_deg"],
        peak_frequency_hz=phase_res["peak_frequency_hz"],
    )


def arrhenius(
    ax: Axes,
    temp_k: ArrayOrColumn,
    rate_k: ArrayOrColumn,
    *,
    top_celsius: bool = True,
    show_ea: bool = True,
    data: ArrayLike | DataContainer | None = None,
    mode: ArrheniusMode | str = "arrhenius_ln",
    color: ColorLike | None = None,
    fit_color: ColorLike | None = None,
    marker_size: float | None = None,
    s: float | None = None,
    linewidth: float | None = None,
    lw: float | None = None,
    show_confidence_band: bool = True,
    confidence_level: float = 0.95,
    band_alpha: float = 0.20,
    show_badge: bool | None = None,
    show_top_celsius_axis: bool | None = None,
    top_celsius_ticks: ArrayLike1D | None = None,
    data_label: str | None = None,
    label: str | None = None,
    fit_label: str | None = None,
    badge_fontsize: float | None = None,
    fontsize: float | None = None,
    zorder: int | None = None,
    legend: bool | str | None = None,
    legend_kw: Mapping[str, object] | None = None,
) -> ArrheniusResult:
    r"""Plot an Arrhenius or Eyring kinetics regression against inverse temperature ($1000/T$).

    Fits rate constants ``k(T)`` versus ``1000 / T`` (K^-1) using ordinary
    least squares, overlays the regression line and Student-t confidence band,
    adds a secondary top temperature axis in degrees Celsius, and extracts
    activation energy ``E_a`` (kJ/mol) or Eyring activation enthalpy
    ``Delta H^ddagger`` (kJ/mol) and entropy ``Delta S^ddagger`` (J/(mol K)).

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to draw the kinetics regression onto.
    temp_k : array-like or str
        1D absolute temperatures in kelvin (K, must be > 0). Accepts a NumPy
        array, sequence, pandas/Polars Series, or column name in ``data``.
    rate_k : array-like or str
        1D positive reaction rate constants matching ``temp_k`` (e.g. s^-1).
        Accepts an array-like or column name resolved against ``data``.
    top_celsius : bool, default True
        Whether to draw a secondary top x-axis with human-readable temperature
        ticks in degrees Celsius (degC).
    show_ea : bool, default True
        Whether to display an inset summary badge reporting fitted ``E_a``
        (or Eyring ``Delta H^ddagger`` and ``Delta S^ddagger``) and ``R^2``.
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame, PyArrow Table, or
        column dict) used when ``temp_k`` or ``rate_k`` are string column names.
    mode : {'arrhenius_ln', 'arrhenius_log10', 'eyring', 'ln', 'log10'}, default 'arrhenius_ln'
        Linearized kinetics form: ``'arrhenius_ln'`` / ``'ln'`` plots
        ``ln(k)`` vs ``1000/T``; ``'arrhenius_log10'`` / ``'log10'`` plots
        ``log10(k)`` vs ``1000/T``; ``'eyring'`` plots ``ln(k/T)`` vs
        ``1000/T`` to extract ``Delta H^ddagger`` and ``Delta S^ddagger``.
    color : str or sequence of float, optional
        Marker color for measured kinetic rate points.
    fit_color : str or sequence of float, optional
        Color for the OLS regression line and confidence band.
    marker_size : float, optional
        Scatter marker area in points^2 (default ``38.0``).
    s : float, optional
        Short alias for ``marker_size``; takes precedence when provided.
    linewidth : float, optional
        Regression line width in points (default ``1.8``).
    lw : float, optional
        Short alias for ``linewidth``; takes precedence when provided.
    show_confidence_band : bool, default True
        Whether to shade the regression mean confidence interval band.
    confidence_level : float, default 0.95
        Two-sided confidence level strictly in ``(0, 1)`` for the regression
        band (e.g. ``0.95`` for a 95% confidence interval).
    band_alpha : float, default 0.20
        Fill opacity in ``[0, 1]`` for the confidence band.
    show_badge : bool or None, optional
        Explicit override for ``show_ea`` controlling the fitted-parameter badge.
    show_top_celsius_axis : bool or None, optional
        Explicit override for ``top_celsius``.
    top_celsius_ticks : array-like of float, optional
        Explicit tick positions in degrees Celsius (degC) for the top axis.
        When ``None``, nice Celsius ticks spanning the data range are chosen
        automatically.
    data_label : str, optional
        Legend label for the measured scatter points.
    label : str, optional
        Fallback alias for ``data_label`` when ``data_label`` is ``None``.
    fit_label : str, optional
        Legend label for the linear regression line.
    badge_fontsize : float, optional
        Font size in points for the kinetic-parameters badge (default ``8.0``).
    fontsize : float, optional
        Short alias for ``badge_fontsize``; takes precedence when provided.
    zorder : int, optional
        Base drawing order for the scatter markers and regression overlay.
    legend : bool, str, or None, optional
        Optional legend placement (``True``, ``False``, or location string).
    legend_kw : Mapping or None, optional
        Additional keyword arguments forwarded to the axes legend builder.

    Returns
    -------
    ArrheniusResult
        TypedDict containing ``'mode'``, ``'n_points'``, ``'slope'``,
        ``'intercept'``, ``'ea_kj_mol'``, ``'ea_se_kj_mol'``,
        ``'pre_exponential'``, ``'delta_h_kj_mol'``, ``'delta_s_j_mol_k'``,
        ``'r_squared'``, and ``'top_celsius_ticks'``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import arrhenius
    >>> rng = np.random.default_rng(7)
    >>> temp_k = np.array([293.15, 303.15, 313.15, 323.15, 333.15, 343.15, 353.15])
    >>> ea_j_mol = 64500.0
    >>> rate_k = 4.2e8 * np.exp(-ea_j_mol / (8.3144626 * temp_k)) * rng.normal(1.0, 0.04, size=temp_k.size)
    >>> fig, ax = plt.subplots(refwidth=4.2)
    >>> res = arrhenius(
    ...     ax,
    ...     temp_k,
    ...     rate_k,
    ...     mode="arrhenius_ln",
    ...     top_celsius=True,
    ...     show_ea=True,
    ...     data_label="Measured $k(T)$",
    ...     fit_label="Arrhenius OLS fit",
    ... )
    >>> fig.save("arrhenius_kinetics.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    tk, ks = _coerce_equal_1d(
        temp_k, rate_k, "temp_k", "rate_k", data=data, **_REAL_1D_KW
    )

    res: ArrheniusResult = handle.add_arrhenius(
        axes_id,
        tk,
        ks,
        mode=str(mode),
        color=_coerce_color(color),
        fit_color=_coerce_color(fit_color),
        marker_size=_coerce_pos(
            s if s is not None else (38.0 if marker_size is None else marker_size),
            "marker_size",
        ),
        linewidth=_coerce_pos(
            lw if lw is not None else (1.8 if linewidth is None else linewidth),
            "linewidth",
        ),
        show_confidence_band=bool(show_confidence_band),
        confidence_level=_coerce_float(
            confidence_level,
            "confidence_level",
            min_val=0.0,
            max_val=1.0,
            strict_min=True,
            strict_max=True,
        ),
        band_alpha=_coerce_alpha(band_alpha, "band_alpha"),
        show_badge=bool(show_badge) if show_badge is not None else bool(show_ea),
        show_top_celsius_axis=(
            bool(show_top_celsius_axis)
            if show_top_celsius_axis is not None
            else bool(top_celsius)
        ),
        top_celsius_ticks=_coerce_1d(top_celsius_ticks, name="top_celsius_ticks")
        if top_celsius_ticks is not None
        else None,
        data_label=str(data_label)
        if data_label is not None
        else (str(label) if label is not None else None),
        fit_label=str(fit_label) if fit_label is not None else None,
        badge_fontsize=_coerce_pos(
            fontsize
            if fontsize is not None
            else (8.0 if badge_fontsize is None else badge_fontsize),
            "badge_fontsize",
        ),
        zorder=int(zorder) if zorder is not None else None,
    )
    _finish_axes_plot(ax, legend, legend_kw)
    return res
