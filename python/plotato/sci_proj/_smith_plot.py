"""Smith chart grid and impedance locus plotting helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from .._typing import ArrayLike, ColorLike, ColorSequence

if TYPE_CHECKING:
    from .._typing_protocols import _AxesMixinHost
    from ..axes import Axes

import numpy as np

from ._common import (
    first_not_none,
    fmt_clean_number,
    inspect_axes_theme,
)
from ._common import (
    normalize_color_str as _normalize_color,
)
from ._common import (
    unwrap_axes as _require_axes,
)
from ._smith_transforms import (
    DEFAULT_REACTANCE_ARCS,
    DEFAULT_RESISTANCE_CIRCLES,
    _coerce_optional_float_seq,
    _extract_impedance_pair,
    _normalize_linestyle,
    _normalize_marker,
    _resolve_frequency_annotations,
)


def _outward_alignment(ux: float, uy: float) -> tuple[str, str]:
    ha = "left" if ux > 0.15 else ("right" if ux < -0.15 else "center")
    va = "bottom" if uy > 0.15 else ("top" if uy < -0.15 else "center")
    return ha, va


def _emit_smith_labels(
    ax: Axes | _AxesMixinHost,
    handle: object,
    axes_id: int,
    *,
    r_vals: Sequence[float] | np.ndarray,
    x_vals: Sequence[float] | np.ndarray,
    vswr_vals: Sequence[float] | np.ndarray | None,
    show_vswr_labels: bool,
    label_color: str | None,
    vswr_color: str | None,
    label_fontsize: float,
) -> None:
    """Place Smith chart labels with crisp white/theme halos behind R and VSWR text."""
    is_dark, bg_hex, theme_lbl, _ = inspect_axes_theme(handle, axes_id)
    eff_lbl_col = label_color or theme_lbl
    eff_vswr_col = vswr_color or ("#f59e0b" if is_dark else "#d95f2b")
    eff_fs = (
        label_fontsize
        if (math.isfinite(label_fontsize) and label_fontsize > 0)
        else 7.8
    )
    halo_bbox = {
        "facecolor": bg_hex if is_dark else "white",
        "edgecolor": "none",
        "alpha": 0.82,
        "pad": 1.0,
    }

    if show_vswr_labels and vswr_vals is not None:
        vswr_fs = max(6.0, eff_fs * 0.9)
        for s_raw in vswr_vals:
            s = float(s_raw)
            if not math.isfinite(s) or s <= 1.0:
                continue
            rho = (s - 1.0) / (s + 1.0)
            if 1e-9 < rho < 1.0:
                ax.text(
                    0.0,
                    -rho - 0.018,
                    f"VSWR {fmt_clean_number(s)}",
                    color=eff_vswr_col,
                    fontsize=vswr_fs,
                    ha="center",
                    va="top",
                    bbox=halo_bbox,
                )

    ax.text(
        -1.06, 0.0, "0", color=eff_lbl_col, fontsize=eff_fs, ha="right", va="center"
    )
    ax.text(1.06, 0.0, "∞", color=eff_lbl_col, fontsize=eff_fs, ha="left", va="center")

    for r_raw in r_vals:
        r = float(r_raw)
        if not math.isfinite(r) or r <= 0.0:
            continue
        gr = (r - 1.0) / (r + 1.0)
        if math.isfinite(gr):
            ax.text(
                gr - 0.018,
                0.022,
                fmt_clean_number(r),
                color=eff_lbl_col,
                fontsize=eff_fs,
                ha="right",
                va="bottom",
                bbox=halo_bbox,
            )

    rim_r = 1.065
    for x_raw in x_vals:
        x = float(x_raw)
        if not math.isfinite(x) or abs(x) <= 1e-12:
            continue
        denom = 1.0 + x * x
        u, v = (x * x - 1.0) / denom, (2.0 * x) / denom
        if math.isfinite(u) and math.isfinite(v):
            ha, va = _outward_alignment(u, v)
            prefix = "+j" if x > 0.0 else "-j"
            ax.text(
                u * rim_r,
                v * rim_r,
                f"{prefix}{fmt_clean_number(abs(x))}",
                color=eff_lbl_col,
                fontsize=eff_fs,
                ha=ha,
                va=va,
            )


def smith_grid(
    ax: Axes,
    admittance: bool = False,
    vswr: float | Sequence[float] | np.ndarray | Any | None = None,
    *,
    resistance_circles: Sequence[float] | np.ndarray | Any | None = None,
    reactance_arcs: Sequence[float] | np.ndarray | Any | None = None,
    show_labels: bool = True,
    show_vswr_labels: bool = True,
    border_color: Any = None,
    border_linewidth: float = 1.25,
    grid_color: Any = None,
    grid_linewidth: float = 0.65,
    grid_alpha: float = 0.65,
    admittance_color: Any = None,
    admittance_linewidth: float = 0.55,
    admittance_linestyle: str = "--",
    admittance_alpha: float = 0.38,
    vswr_color: Any = None,
    vswr_linewidth: float = 0.85,
    vswr_linestyle: str = "--",
    vswr_alpha: float = 0.78,
    label_color: Any = None,
    label_fontsize: float = 7.8,
    curve_samples: int = 160,
    admittance_grid: bool | None = None,
    vswr_circles: float | Sequence[float] | np.ndarray | Any | None = None,
) -> Any:
    """Configure ``ax`` as a Smith chart and render its impedance/admittance grid.

    Draws the unit reflection-coefficient circle, constant normalized
    resistance circles ``r = R / Z0``, constant normalized reactance arcs
    ``x = X / Z0``, optional rotated admittance overlay (immittance chart),
    optional concentric constant-VSWR circles, and clean haloed axis labels.

    Parameters
    ----------
    ax : Axes
        Target Plotato :class:`Axes` instance to configure as a Smith chart.
    admittance : bool, default False
        When ``True``, overlay the rotated constant-conductance/susceptance
        admittance grid (immittance Smith chart).
    vswr : float, sequence of float, ndarray, or None, optional
        One or more constant-VSWR circle levels (> 1.0, e.g. ``[1.5, 2.0, 3.0]``)
        drawn concentrically around the matched center ``Gamma = 0``.
    resistance_circles : sequence of float, ndarray, or None, optional
        Normalized resistance circle values ``r = R / Z0`` to render. Defaults
        to ``(0.2, 0.5, 1.0, 2.0, 5.0)``.
    reactance_arcs : sequence of float, ndarray, or None, optional
        Normalized reactance arc values ``x = X / Z0`` (positive = inductive
        upper half, negative = capacitive lower half). Defaults to
        ``(-5, -2, -1, -0.5, -0.2, 0.2, 0.5, 1, 2, 5)``.
    show_labels : bool, default True
        Whether to draw normalized resistance, reactance (``+j``/``-j``),
        short/open (``0``/``infinity``), and VSWR labels.
    show_vswr_labels : bool, default True
        Whether to label each concentric constant-VSWR circle when
        ``show_labels=True``.
    border_color : str, tuple of float, or None, optional
        Stroke color for the outer ``|Gamma| = 1`` unit circle.
    border_linewidth : float, default 1.25
        Stroke width in points for the outer unit circle.
    grid_color : str, tuple of float, or None, optional
        Stroke color for constant-resistance circles and reactance arcs.
    grid_linewidth : float, default 0.65
        Stroke width in points for impedance grid curves.
    grid_alpha : float, default 0.65
        Opacity in ``[0, 1]`` for impedance grid curves.
    admittance_color : str, tuple of float, or None, optional
        Stroke color for the optional admittance grid overlay.
    admittance_linewidth : float, default 0.55
        Stroke width in points for the admittance grid overlay.
    admittance_linestyle : str, default '--'
        Dash pattern for the admittance grid overlay.
    admittance_alpha : float, default 0.38
        Opacity in ``[0, 1]`` for the admittance grid overlay.
    vswr_color : str, tuple of float, or None, optional
        Stroke and label color for concentric constant-VSWR circles.
    vswr_linewidth : float, default 0.85
        Stroke width in points for constant-VSWR circles.
    vswr_linestyle : str, default '--'
        Dash pattern for constant-VSWR circles.
    vswr_alpha : float, default 0.78
        Opacity in ``[0, 1]`` for constant-VSWR circles.
    label_color : str, tuple of float, or None, optional
        Text color for resistance and reactance labels.
    label_fontsize : float, default 7.8
        Font size in points for Smith chart grid labels.
    curve_samples : int, default 160
        Number of polyline vertices per circle or arc (clamped to ``>= 24``).
    admittance_grid : bool or None, optional
        Explicit alias overriding ``admittance`` when not ``None``.
    vswr_circles : float, sequence of float, ndarray, or None, optional
        Explicit alias overriding ``vswr`` when not ``None``.

    Returns
    -------
    Axes
        The configured Smith chart :class:`Axes` instance.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import smith_grid, smith_impedance
    >>> freqs = np.linspace(1.0e9, 6.0e9, 100)
    >>> z_patch = 50.0 * (0.9 + 0.35 * np.cos(freqs / 1.2e9) + 1j * 0.7 * np.sin(freqs / 1.1e9))
    >>> fig, ax = plt.subplots(refwidth=4.0)
    >>> smith_grid(ax, admittance=True, vswr=[1.5, 2.0])
    >>> smith_impedance(ax, z_patch, z0=50.0, freqs=freqs, label="Patch antenna")
    >>> fig.save("smith_chart_grid.svg")
    """
    handle, axes_id = _require_axes(ax)
    eff_admittance = bool(admittance if admittance_grid is None else admittance_grid)
    r_arr = _coerce_optional_float_seq(resistance_circles, name="resistance_circles")
    x_arr = _coerce_optional_float_seq(reactance_arcs, name="reactance_arcs")
    vswr_arr = _coerce_optional_float_seq(
        first_not_none(vswr_circles, vswr), name="vswr"
    )
    eff_vswr_color = _normalize_color(vswr_color)
    eff_label_color = _normalize_color(label_color)
    want_labels = bool(show_labels)

    handle.add_smith_grid(
        axes_id,
        resistance_circles=r_arr,
        reactance_arcs=x_arr,
        admittance_grid=eff_admittance,
        vswr_circles=vswr_arr,
        show_labels=False,
        show_vswr_labels=False,
        border_color=_normalize_color(border_color),
        border_linewidth=float(border_linewidth),
        grid_color=_normalize_color(grid_color),
        grid_linewidth=float(grid_linewidth),
        grid_alpha=float(grid_alpha),
        admittance_color=_normalize_color(admittance_color),
        admittance_linewidth=float(admittance_linewidth),
        admittance_linestyle=_normalize_linestyle(admittance_linestyle),
        admittance_alpha=float(admittance_alpha),
        vswr_color=eff_vswr_color,
        vswr_linewidth=float(vswr_linewidth),
        vswr_linestyle=_normalize_linestyle(vswr_linestyle),
        vswr_alpha=float(vswr_alpha),
        label_color=eff_label_color,
        label_fontsize=float(label_fontsize),
        curve_samples=max(24, int(curve_samples)),
    )

    if want_labels:
        handle.format_axes(axes_id, xlim=(-1.24, 1.24), ylim=(-1.24, 1.24))
        _emit_smith_labels(
            ax,
            handle,
            axes_id,
            r_vals=DEFAULT_RESISTANCE_CIRCLES if r_arr is None else r_arr,
            x_vals=DEFAULT_REACTANCE_ARCS if x_arr is None else x_arr,
            vswr_vals=vswr_arr,
            show_vswr_labels=bool(show_vswr_labels),
            label_color=eff_label_color,
            vswr_color=eff_vswr_color,
            label_fontsize=float(label_fontsize),
        )
    return ax


def smith_impedance(
    ax: Axes,
    z: ArrayLike,
    z0: float = 50.0,
    freqs: Any | None = None,
    *,
    color: ColorLike | ColorSequence | None = None,
    linewidth: float = 1.8,
    linestyle: str = "-",
    alpha: float = 0.95,
    label: str | None = None,
    marker: str | None = "none",
    markersize: float = 4.0,
    freq_markers: Sequence[tuple[int, str]]
    | Sequence[int]
    | Mapping[int, str]
    | None = None,
    freq_unit: str | None = None,
    max_freq_markers: int = 4,
    freq_marker_size: float = 36.0,
    freq_marker_shape: str = "o",
    freq_label_fontsize: float = 7.8,
    show_start_marker: bool = True,
    show_end_marker: bool = True,
    endpoint_marker_size: float = 48.0,
    start_label: str | None = None,
    end_label: str | None = None,
    zorder: int | None = None,
    lw: float | None = None,
    ls: str | None = None,
) -> np.ndarray:
    """Plot a complex impedance sweep ``z`` normalized by ``z0`` onto a Smith chart.

    Transforms complex impedances ``Z(f)`` into reflection coefficients
    ``Gamma = (Z - Z0) / (Z + Z0)``, draws the locus trace, highlights start
    and end frequency points, and annotates interior frequency markers.

    Parameters
    ----------
    ax : Axes
        Target Smith chart :class:`Axes` instance (typically configured with
        :func:`smith_grid`).
    z : complex, array-like, tuple, Mapping, or DataFrame
        Impedance locus in ohms (or normalized when ``z0=1.0``). Accepts a 1D
        complex array/sequence, a ``(z_real, z_imag)`` tuple of 1D arrays, an
        ``(N, 2)`` real array, a dict, or a pandas/Polars DataFrame containing
        columns such as ``('z_real', 'z_imag')``, ``('r', 'x')``, or ``'z'``.
    z0 : float, default 50.0
        Characteristic reference impedance in ohms (e.g. ``50.0`` or ``75.0``
        Ohm).
    freqs : array-like, str, Mapping, or None, optional
        1D excitation frequencies (in Hz by default, or in ``freq_unit``)
        matching the length of ``z``, a column name resolved against a tabular
        ``z``, or a sparse ``{index: label}`` mapping / list of
        ``(index, label)`` pairs for explicit callouts.
    color : str, tuple of float, or None, optional
        Trace and marker color (hex string, named color, or RGB/RGBA tuple).
    linewidth : float, default 1.8
        Impedance locus stroke width in points.
    linestyle : str, default '-'
        Impedance locus dash pattern (e.g. ``'-'``, ``'--'``, ``':'``).
    alpha : float, default 0.95
        Trace and marker opacity in ``[0, 1]``.
    label : str or None, optional
        Legend label for this impedance locus.
    marker : str or None, default 'none'
        Optional marker glyph drawn at every frequency sample along the trace.
    markersize : float, default 4.0
        Per-sample marker size in points when ``marker`` is not ``'none'``.
    freq_markers : sequence of (int, str), sequence of int, Mapping, or None, optional
        Explicit frequency callout markers specified as ``(index, label)``
        tuples, a dict ``{index: label}``, or integer sample indices formatted
        from ``freqs``.
    freq_unit : str or None, optional
        Fixed unit string appended to formatted frequency values (e.g.
        ``'GHz'``). When ``None``, SI prefixes (Hz, kHz, MHz, GHz, THz) are
        chosen automatically from Hz values.
    max_freq_markers : int, default 4
        Maximum number of interior frequency callouts selected automatically
        when ``freqs`` is provided without explicit ``freq_markers``.
    freq_marker_size : float, default 36.0
        Marker area in points^2 for interior frequency callout markers.
    freq_marker_shape : str, default 'o'
        Marker glyph for interior frequency callouts.
    freq_label_fontsize : float, default 7.8
        Font size in points for frequency callout text annotations.
    show_start_marker : bool, default True
        Whether to highlight the first valid frequency point along the sweep.
    show_end_marker : bool, default True
        Whether to highlight the last valid frequency point along the sweep.
    endpoint_marker_size : float, default 48.0
        Marker area in points^2 for the start and end sweep markers.
    start_label : str or None, optional
        Custom text label for the sweep start point (auto-formatted from
        ``freqs[0]`` when ``None``).
    end_label : str or None, optional
        Custom text label for the sweep end point (auto-formatted from
        ``freqs[-1]`` when ``None``).
    zorder : int or None, optional
        Drawing order for the impedance locus and frequency markers.
    lw : float or None, optional
        Short alias for ``linewidth``; takes precedence when provided.
    ls : str or None, optional
        Short alias for ``linestyle``; takes precedence when provided.

    Returns
    -------
    numpy.ndarray
        1D ``complex128`` array of plotted reflection coefficients ``Gamma``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj import smith_grid, smith_impedance
    >>> freqs = np.linspace(0.5e9, 4.5e9, 90)
    >>> omega = 2.0 * np.pi * freqs
    >>> z_rlc = 42.0 + 1j * (omega * 3.2e-9 - 1.0 / (omega * 1.8e-12))
    >>> fig, ax = plt.subplots(refwidth=4.0)
    >>> smith_grid(ax, vswr=[1.5, 2.5])
    >>> gamma = smith_impedance(
    ...     ax,
    ...     z_rlc,
    ...     z0=50.0,
    ...     freqs=freqs,
    ...     color="#0f766e",
    ...     label="Series RLC load",
    ... )
    >>> fig.save("smith_impedance_rlc.svg")
    """
    handle, axes_id = _require_axes(ax)
    z0_f = float(z0)
    zr, zi = _extract_impedance_pair(z)
    resolved_markers, eff_start_lbl, eff_end_lbl = _resolve_frequency_annotations(
        zr=zr,
        zi=zi,
        z0=z0_f,
        z_source=z,
        freqs=freqs,
        freq_markers=freq_markers,
        freq_unit=freq_unit,
        max_freq_markers=max_freq_markers,
        show_start_marker=bool(show_start_marker),
        show_end_marker=bool(show_end_marker),
        start_label=start_label,
        end_label=end_label,
    )

    gammas = handle.add_smith_impedance(
        axes_id,
        zr,
        zi,
        z0=z0_f,
        color=_normalize_color(color),
        linewidth=float(first_not_none(lw, linewidth)),
        linestyle=_normalize_linestyle(first_not_none(ls, linestyle)),
        alpha=float(alpha),
        label=label,
        marker=_normalize_marker(marker),
        markersize=float(markersize),
        freq_markers=resolved_markers,
        freq_marker_size=float(freq_marker_size),
        freq_marker_shape=_normalize_marker(freq_marker_shape),
        freq_label_fontsize=float(freq_label_fontsize),
        show_start_marker=bool(show_start_marker),
        show_end_marker=bool(show_end_marker),
        endpoint_marker_size=float(endpoint_marker_size),
        start_label=eff_start_lbl,
        end_label=eff_end_lbl,
        zorder=int(zorder) if zorder is not None else None,
    )
    if not gammas:
        return np.empty(0, dtype=np.complex128)
    g_arr = np.asarray(gammas, dtype=np.float64)
    return np.ascontiguousarray(g_arr[:, 0] + 1j * g_arr[:, 1], dtype=np.complex128)
