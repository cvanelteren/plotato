"""Electrochemistry and chemical kinetics plotting helpers for Plotato.

High-level Python wrappers over Plotato's pure-Rust electrochemistry primitives
on ``FigureHandle`` (cyclic voltammetry, Nyquist/Bode impedance, and
Arrhenius/Eyring kinetics).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeAlias, TypedDict

import numpy as np
import numpy.typing as npt

from ._common import (
    TupleResultMixin,
    coerce_1d_float64 as _common_coerce_1d,
    coerce_alpha as _coerce_alpha,
    coerce_equal_1d as _coerce_equal_1d,
    coerce_float as _coerce_float,
    coerce_nonneg as _coerce_nonneg,
    coerce_nonneg_int as _coerce_nonneg_int,
    coerce_pos as _coerce_pos,
    coerce_single_color_str as _coerce_color,
    finish_axes_plot as _finish_axes_plot,
    is_missing_scalar as _is_missing_scalar,
    mutate_axes_spec as _mutate_axes_spec,
    raw_to_numpy_array as _common_raw_to_numpy_array,
    unwrap_axes as _resolve_axes,
    unwrap_raw as _unwrap_raw,
)

if TYPE_CHECKING:
    from ..axes import Axes
    from ..figure import AxesGrid, Figure

__all__ = [
    "ArrheniusMode",
    "ArrheniusResult",
    "BodeResult",
    "CvConvention",
    "CvPeakDict",
    "CyclicVoltammetryResult",
    "FrequencyCalloutDict",
    "NyquistResult",
    "RandlesFitDict",
    "TopAxisTickDict",
    "arrhenius",
    "bode",
    "cyclic_voltammetry",
    "nyquist",
]

ArrayLike1D: TypeAlias = Sequence[Any] | npt.NDArray[Any] | Any
ArrayOrColumn: TypeAlias = ArrayLike1D | str
ColorLike: TypeAlias = str | Sequence[float] | npt.NDArray[Any]
CvConvention: TypeAlias = Literal["iupac", "us"]
ArrheniusMode: TypeAlias = Literal[
    "arrhenius_ln", "arrhenius_log10", "eyring", "ln", "log10"
]


class CvPeakDict(TypedDict):
    """Detected oxidation or reduction peak in a cyclic voltammogram.

    Attributes
    ----------
    potential : float
        Peak potential in ``potential_unit`` (e.g. V vs. Ag/AgCl).
    current : float
        Peak current in ``current_unit`` (e.g. mA or uA).
    index : int
        Sample index of the peak in the input ``potential``/``current`` arrays.
    """

    potential: float
    current: float
    index: int


class CyclicVoltammetryResult(TypedDict):
    """Summary dictionary returned by :func:`cyclic_voltammetry`.

    Attributes
    ----------
    anodic_peak : CvPeakDict or None
        Detected anodic (oxidation) peak, or ``None`` if not found.
    cathodic_peak : CvPeakDict or None
        Detected cathodic (reduction) peak, or ``None`` if not found.
    delta_ep : float or None
        Peak-to-peak potential separation ``|E_pa - E_pc|`` in
        ``potential_unit``, or ``None`` when either peak is missing.
    e_half : float or None
        Midpoint (formal) half-wave potential ``0.5 * (E_pa + E_pc)`` in
        ``potential_unit``, or ``None`` when either peak is missing.
    peak_current_ratio : float or None
        Ratio of absolute anodic to cathodic peak currents ``|I_pa / I_pc|``.
    arrows_emitted : int
        Number of directional scan arrows drawn along the voltammogram trace.
    convention : {'iupac', 'us'}
        Effective plotting convention applied to the axes.
    """

    anodic_peak: CvPeakDict | None
    cathodic_peak: CvPeakDict | None
    delta_ep: float | None
    e_half: float | None
    peak_current_ratio: float | None
    arrows_emitted: int
    convention: CvConvention


class FrequencyCalloutDict(TypedDict):
    """Frequency decade annotation placed along a Nyquist impedance curve.

    Attributes
    ----------
    index : int
        Sample index of the annotated point in the impedance arrays.
    frequency_hz : float
        Excitation frequency in hertz (Hz).
    z_real : float
        Real impedance component ``Z'`` at the callout point.
    neg_z_imag : float
        Plotted imaginary coordinate (``-Z''`` when ``negate_imag=True``).
    label : str
        Formatted frequency callout text (e.g. ``"10 kHz"`` or ``"1 Hz"``).
    """

    index: int
    frequency_hz: float
    z_real: float
    neg_z_imag: float
    label: str


class RandlesFitDict(TypedDict):
    """Fitted Randles equivalent-circuit semicircle parameters from :func:`nyquist`.

    Attributes
    ----------
    r_s : float
        Uncompensated solution/ohmic resistance (in ``unit``, typically Ohm).
    r_ct : float
        Charge-transfer resistance equal to the semicircle diameter.
    c_dl : float or None
        Estimated double-layer capacitance in Farads (F) when frequencies are
        provided, otherwise ``None``.
    center_x : float
        Real-axis center ``r_s + 0.5 * r_ct`` of the fitted semicircle.
    radius : float
        Semicircle radius ``0.5 * r_ct``.
    r_squared : float
        Coefficient of determination ``R^2`` of the circular fit.
    """

    r_s: float
    r_ct: float
    c_dl: float | None
    center_x: float
    radius: float
    r_squared: float


class NyquistResult(TypedDict):
    """Summary dictionary returned by :func:`nyquist`.

    Attributes
    ----------
    frequency_callouts : list of FrequencyCalloutDict
        Metadata for each frequency decade label placed on the Nyquist plot.
    randles_fit : RandlesFitDict or None
        Fitted Randles semicircle parameters when ``fit_randles=True``, else
        ``None``.
    """

    frequency_callouts: list[FrequencyCalloutDict]
    randles_fit: RandlesFitDict | None


class TopAxisTickDict(TypedDict):
    """Single Celsius tick descriptor on the top axis of an Arrhenius/Eyring plot.

    Attributes
    ----------
    x_position : float
        Corresponding bottom-axis coordinate ``1000 / T`` in K^-1.
    temp_c : float
        Temperature in degrees Celsius (degC).
    label : str
        Formatted tick label string.
    """

    x_position: float
    temp_c: float
    label: str


class ArrheniusResult(TypedDict):
    """Regression summary dictionary returned by :func:`arrhenius`.

    Attributes
    ----------
    mode : str
        Normalized kinetics regression mode (``'arrhenius_ln'``,
        ``'arrhenius_log10'``, or ``'eyring'``).
    n_points : int
        Number of valid finite ``(T, k)`` observations included in the fit.
    slope : float
        Linear regression slope with respect to ``1000 / T`` (K^-1).
    intercept : float
        Linear regression y-intercept.
    ea_kj_mol : float
        Activation energy ``E_a`` in kJ/mol.
    ea_se_kj_mol : float or None
        Standard error of ``E_a`` in kJ/mol when ``n_points >= 3``, else ``None``.
    pre_exponential : float
        Arrhenius pre-exponential frequency factor ``A`` (same units as ``rate_k``).
    delta_h_kj_mol : float or None
        Activation enthalpy ``Delta H^ddagger`` in kJ/mol in ``'eyring'`` mode,
        otherwise ``None``.
    delta_s_j_mol_k : float or None
        Activation entropy ``Delta S^ddagger`` in J/(mol K) in ``'eyring'``
        mode, otherwise ``None``.
    r_squared : float
        Coefficient of determination ``R^2`` of the linear regression.
    top_celsius_ticks : list of TopAxisTickDict
        Tick placements computed for the secondary top Celsius temperature axis.
    """

    mode: str
    n_points: int
    slope: float
    intercept: float
    ea_kj_mol: float
    ea_se_kj_mol: float | None
    pre_exponential: float
    delta_h_kj_mol: float | None
    delta_s_j_mol_k: float | None
    r_squared: float
    top_celsius_ticks: list[TopAxisTickDict]


@dataclass
class BodeResult(TupleResultMixin):
    """Result returned by :func:`bode` (supports attribute, dict, and 2-tuple access).

    Attributes
    ----------
    fig : Figure
        Plotato figure containing the stacked magnitude and phase panels.
    ax_mag : Axes
        Upper axes showing impedance magnitude ``|Z|`` versus frequency ``f``.
    ax_phase : Axes
        Lower axes showing phase angle versus frequency ``f``.
    axs : AxesGrid or tuple of (Axes, Axes)
        Two-panel axes collection ``(ax_mag, ax_phase)``.
    frequencies : list of float
        Filtered finite positive frequencies in Hz.
    magnitudes : list of float
        Computed impedance magnitudes ``|Z|`` at ``frequencies``.
    phase_deg : list of float
        Plotted phase angles in degrees (negated when ``negate_phase=True``).
    min_magnitude : float or None
        Minimum impedance magnitude across ``frequencies``.
    max_magnitude : float or None
        Maximum impedance magnitude across ``frequencies``.
    peak_phase_deg : float or None
        Peak plotted phase angle in degrees.
    peak_frequency_hz : float or None
        Frequency in Hz at which ``peak_phase_deg`` occurs.
    """

    _DICT_KEYS: ClassVar[tuple[str, ...]] = (
        "frequencies",
        "magnitudes",
        "phase_deg",
        "min_magnitude",
        "max_magnitude",
        "peak_phase_deg",
        "peak_frequency_hz",
    )
    _EXTRA_KEYS: ClassVar[tuple[str, ...]] = (
        "fig",
        "figure",
        "ax_mag",
        "ax_phase",
        "axs",
        "axes",
    )
    _KEY_ALIASES: ClassVar[dict[str, str]] = {"figure": "fig", "axes": "axs"}
    _TUPLE_ATTRS: ClassVar[tuple[str, ...]] = ("fig", "axs")

    fig: Figure
    ax_mag: Axes
    ax_phase: Axes
    axs: AxesGrid | tuple[Axes, Axes]
    frequencies: list[float]
    magnitudes: list[float]
    phase_deg: list[float]
    min_magnitude: float | None
    max_magnitude: float | None
    peak_phase_deg: float | None
    peak_frequency_hz: float | None

    @property
    def figure(self) -> Figure:
        """Alias for :attr:`fig`, the parent :class:`Figure` instance."""
        return self.fig

    @property
    def axes(self) -> AxesGrid | tuple[Axes, Axes]:
        """Alias for :attr:`axs`, the ``(ax_mag, ax_phase)`` axes container."""
        return self.axs


_REAL_1D_KW: dict[str, Any] = {"reject_none_or_bool": True, "reject_complex": True}


def _coerce_1d(
    values: Any, *, data: Any = None, name: str = "values"
) -> npt.NDArray[np.float64]:
    return _common_coerce_1d(values, data=data, name=name, **_REAL_1D_KW)


def _coerce_impedance_arrays(
    z_real: Any,
    z_imag: Any = None,
    *,
    data: Any = None,
    allow_real_only: bool = False,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Extract contiguous ``(z_real, z_imag)`` ``float64`` arrays from real pairs or complex ``z``."""
    if z_imag is not None:
        return _coerce_equal_1d(
            z_real, z_imag, "z_real", "z_imag", data=data, **_REAL_1D_KW
        )

    raw = _unwrap_raw(z_real, data=data, name="z")
    if raw is None or isinstance(raw, (bool, np.bool_)):
        raise TypeError(
            f"z must be complex or a (z_real, z_imag) pair, got {type(raw).__name__}"
        )

    arr = _common_raw_to_numpy_array(raw, preserve_complex=True)
    if arr.ndim == 0:
        raise ValueError("z must be 1-dimensional, got a 0D scalar")
    if arr.ndim == 2:
        if arr.shape[1] == 2 and not np.issubdtype(arr.dtype, np.complexfloating):
            return (
                np.ascontiguousarray(arr[:, 0], dtype=np.float64),
                np.ascontiguousarray(arr[:, 1], dtype=np.float64),
            )
        if arr.shape[0] == 1 or arr.shape[1] == 1:
            arr = arr.reshape(-1)
        else:
            raise ValueError(
                f"z must be 1D complex or shape (N, 2), got shape {arr.shape}"
            )
    elif arr.ndim > 2:
        raise ValueError(f"z must be 1-dimensional, got shape {arr.shape}")

    if arr.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty
    if np.issubdtype(arr.dtype, np.complexfloating):
        return (
            np.ascontiguousarray(arr.real, dtype=np.float64),
            np.ascontiguousarray(arr.imag, dtype=np.float64),
        )

    real_only_err = (
        "z_imag must be provided unless z is complex-valued or an (N, 2) array"
    )
    if arr.dtype == object:
        items = arr.tolist()
        if not allow_real_only and not any(
            isinstance(v, (complex, np.complexfloating)) for v in items
        ):
            raise ValueError(real_only_err)
        zr = np.empty(len(items), dtype=np.float64)
        zi = np.empty(len(items), dtype=np.float64)
        for i, v in enumerate(items):
            if _is_missing_scalar(v):
                zr[i] = zi[i] = math.nan
            elif isinstance(v, (complex, np.complexfloating)):
                zr[i], zi[i] = float(v.real), float(v.imag)
            else:
                zr[i], zi[i] = float(v), 0.0
        return zr, zi

    if not allow_real_only:
        raise ValueError(real_only_err)
    zr = np.ascontiguousarray(arr, dtype=np.float64)
    return zr, np.zeros(zr.shape, dtype=np.float64)


def _polish_cv_peak_labels(
    ax: Any, axes_id: int, res: CyclicVoltammetryResult, pot: npt.NDArray[np.float64]
) -> None:
    """Offset ``E_pa``/``E_pc`` labels away from the vertical dashed ``E_1/2`` line."""
    pa, pc, eh = res["anodic_peak"], res["cathodic_peak"], res["e_half"]
    if pa is None and pc is None:
        return
    fp = pot[np.isfinite(pot)]
    nudge = 0.020 * (max(float(np.max(fp) - np.min(fp)), 1e-12) if fp.size else 1.0)

    def _mutate(ax_spec: dict[str, Any]) -> bool:
        anns = ax_spec.get("annotations")
        if not isinstance(anns, list) or not anns:
            return False
        invert_x = bool(ax_spec.get("config", {}).get("invert_x", False))
        changed = False
        for prefix, peak, default_side in (
            ("$E_{\\mathrm{pa}} = ", pa, 1.0),
            ("$E_{\\mathrm{pc}} = ", pc, -1.0),
        ):
            if peak is None:
                continue
            px = float(peak["potential"])
            for ann in reversed(anns):
                if (
                    isinstance(ann, dict)
                    and str(ann.get("text", "")).startswith(prefix)
                    and not ann.get("in_axes_fraction", False)
                    and math.isclose(float(ann.get("x", math.nan)), px, abs_tol=1e-9)
                ):
                    side = (
                        default_side
                        if eh is None or math.isclose(px, eh, abs_tol=1e-12)
                        else (1.0 if px > eh else -1.0)
                    )
                    ann["x"] = px + side * nudge
                    ann["align"] = "Left" if ((side > 0.0) ^ invert_x) else "Right"
                    changed = True
                    break
        return changed

    _mutate_axes_spec(ax, axes_id, _mutate)


def _detect_warburg_split_x(
    xc: npt.NDArray[np.float64],
    yc: npt.NDArray[np.float64],
    randles_fit: RandlesFitDict | None,
) -> float | None:
    if randles_fit is not None:
        return float(randles_fit["center_x"]) + 0.85 * float(randles_fit["radius"])
    n = xc.size
    if n < 6:
        return None
    peak = int(np.argmax(yc[: max(3, int(0.85 * n))]))
    if peak >= n - 3:
        return None
    valley = peak + int(np.argmin(yc[peak:]))
    if valley < n - 2 and float(yc[-1] - yc[valley]) > 0.12 * max(
        float(yc[peak] - yc[valley]), 1e-12
    ):
        return float(xc[valley])
    return None


def _polish_nyquist_frequency_labels(
    ax: Any,
    axes_id: int,
    res: NyquistResult,
    zr: npt.NDArray[np.float64],
    zi: npt.NDArray[np.float64],
    negate_imag: bool,
) -> None:
    """Offset Nyquist frequency callouts perpendicular/away from the local curve tangent."""
    callouts = res["frequency_callouts"]
    y_all = -zi if negate_imag else zi
    mask = np.isfinite(zr) & np.isfinite(y_all)
    if not callouts or not np.any(mask):
        return
    orig_idx = np.flatnonzero(mask)
    xf, yf = zr[mask], y_all[mask]
    rev = xf.size >= 2 and float(xf[-1]) < float(xf[0])
    xc, yc = (xf[::-1], yf[::-1]) if rev else (xf, yf)
    orig_to_pos = {
        int(oi): (orig_idx.size - 1 - i if rev else i) for i, oi in enumerate(orig_idx)
    }

    xmin, xmax = float(np.min(xc)), float(np.max(xc))
    ymin, ymax = float(np.min(yc)), float(np.max(yc))
    x_span, raw_y_span = max(xmax - xmin, 1e-12), ymax - ymin
    y_span = raw_y_span if raw_y_span > 1e-12 * x_span else x_span
    ref_span = max(min(x_span, y_span), 0.35 * max(x_span, y_span))
    base_off = 0.085 * ref_span
    warburg_x = _detect_warburg_split_x(xc, yc, res["randles_fit"])
    n_pts = xc.size

    def _mutate(ax_spec: dict[str, Any]) -> bool:
        anns = ax_spec.get("annotations")
        if not isinstance(anns, list) or not anns:
            return False
        placed: list[tuple[float, float]] = []
        used: set[int] = set()
        max_oy, min_ox, max_ox = ymax, xmin, xmax

        for c in callouts:
            lbl, xr, yi = c["label"], float(c["z_real"]), float(c["neg_z_imag"])
            ann_i = next(
                (
                    i
                    for i in range(len(anns) - 1, -1, -1)
                    if i not in used
                    and isinstance(anns[i], dict)
                    and anns[i].get("text") == lbl
                    and not anns[i].get("in_axes_fraction", False)
                ),
                None,
            )
            if ann_i is None:
                continue
            used.add(ann_i)

            pos = orig_to_pos.get(int(c["index"]))
            if pos is not None and n_pts >= 2:
                lo, hi = max(0, pos - 2), min(n_pts - 1, pos + 2)
                if hi == lo:
                    lo, hi = max(0, pos - 1), min(n_pts - 1, pos + 1)
                tx, ty = float(xc[hi] - xc[lo]), float(yc[hi] - yc[lo])
            else:
                tx, ty = 1.0, 0.0

            tnorm = math.hypot(tx, ty)
            if tnorm < 1e-12:
                nx, ny = 0.0, 1.0
            else:
                if tx < 0.0 and abs(tx) >= abs(ty):
                    tx, ty = -tx, -ty
                if warburg_x is not None and xr >= warburg_x and ty > 0.15 * tnorm:
                    nx, ny = ty / tnorm, -tx / tnorm
                    if yi + base_off * ny < ymin - 0.02 * y_span:
                        nx, ny = 0.88, -0.47
                else:
                    nx, ny = -ty / tnorm, tx / tnorm
                    if ny < 0.28:
                        ny = 0.32
                        nn = math.hypot(nx, ny)
                        nx, ny = nx / nn, ny / nn

            off = base_off
            ox, oy = xr + off * nx, yi + off * ny
            if any(
                abs(ox - px) < 0.14 * ref_span and abs(oy - py) < 0.09 * ref_span
                for px, py in placed
            ):
                ox, oy = xr + 1.45 * off * nx, yi + 1.45 * off * ny
            placed.append((ox, oy))
            max_oy, min_ox, max_ox = max(max_oy, oy), min(min_ox, ox), max(max_ox, ox)

            ann = anns[ann_i]
            ann["x"], ann["y"] = ox, oy
            ann["align"] = (
                "Right" if nx < -0.25 else ("Left" if nx > 0.25 else "Center")
            )
            ann["valign"] = (
                "Bottom" if ny > 0.25 else ("Top" if ny < -0.25 else "Center")
            )

        if used and isinstance(cfg := ax_spec.get("config"), dict):
            if cfg.get("ylim") is None and raw_y_span > 1e-12:
                need_y = ((max_oy - ymax) + 0.14 * raw_y_span) / raw_y_span
                cfg["margin_y"] = max(
                    float(cfg.get("margin_y") or 0.0), min(max(need_y, 0.08), 0.38)
                )
            if (
                cfg.get("xlim") is None
                and (extra_x := max(xmin - min_ox, max_ox - xmax, 0.0)) > 0.0
            ):
                need_x = (extra_x + 0.08 * x_span) / x_span
                cfg["margin_x"] = max(
                    float(cfg.get("margin_x") or 0.0), min(max(need_x, 0.06), 0.25)
                )
        return bool(used)

    _mutate_axes_spec(ax, axes_id, _mutate)


def cyclic_voltammetry(
    ax: Axes,
    potential: ArrayOrColumn,
    current: ArrayOrColumn,
    *,
    convention: CvConvention | str = "iupac",
    arrows: bool | int = True,
    annotate_peaks: bool = True,
    data: Any = None,
    cathodic_positive: bool = False,
    color: ColorLike | None = None,
    linewidth: float | None = None,
    lw: float | None = None,
    alpha: float = 0.95,
    label: str | None = None,
    n_arrows_per_sweep: int | None = None,
    arrow_positions: ArrayLike1D | None = None,
    arrow_size: float = 7.0,
    show_e_half: bool = True,
    show_zero_line: bool = True,
    show_summary_badge: bool = True,
    potential_unit: str = "V",
    current_unit: str = "mA",
    reference_electrode: str | None = None,
    label_fontsize: float | None = None,
    fontsize: float | None = None,
    zorder: int | None = None,
    legend: bool | str | None = None,
    legend_kw: Mapping[str, Any] | None = None,
) -> CyclicVoltammetryResult:
    r"""Plot a cyclic voltammogram ($I$ vs $E$) with scan arrows and redox peak metrics.

    Draws an ordered potential-sweep voltammogram under either IUPAC (positive
    potential right, anodic current up) or US/polarographic (negative potential
    right) conventions, overlays directional scan-rate arrows, and computes
    anodic/cathodic peak potentials (``E_pa``, ``E_pc``), half-wave potential
    ``E_1/2``, peak separation ``Delta E_p``, and peak current ratio.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to render the cyclic voltammogram onto.
    potential : array-like or str
        1D ordered sweep potential values in ``potential_unit`` (default V).
        Accepts a NumPy array, Python sequence, pandas/Polars Series, or a
        column name string resolved against ``data``.
    current : array-like or str
        1D measured current (or current density) matching ``potential`` in
        ``current_unit`` (default mA). Accepts an array-like or column name in
        ``data``.
    convention : {'iupac', 'us'}, default 'iupac'
        Electrochemical sign and axis convention. ``'iupac'`` places more
        positive potentials to the right with positive anodic current upward;
        ``'us'`` inverts the potential axis so cathodic potentials increase to
        the right.
    arrows : bool or int, default True
        Controls directional sweep arrows along forward and reverse branches.
        Pass ``True`` to draw 2 arrows per sweep (or ``n_arrows_per_sweep``),
        ``False`` to suppress arrows, or a non-negative ``int`` to set the
        number of arrows per sweep.
    annotate_peaks : bool, default True
        Whether to mark and label the detected anodic (``E_pa``) and cathodic
        (``E_pc``) redox peaks.
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame, PyArrow Table, or
        column dict) used when ``potential`` or ``current`` are column names.
    cathodic_positive : bool, default False
        Set ``True`` if the input ``current`` array uses positive values for
        cathodic (reduction) current so peak classification flips accordingly.
    color : str or sequence of float, optional
        Voltammogram trace color (hex string, named color, or RGB/RGBA tuple).
    linewidth : float, optional
        Trace stroke width in points (defaults to ``1.8`` when omitted).
    lw : float, optional
        Short alias for ``linewidth``; takes precedence when provided.
    alpha : float, default 0.95
        Trace opacity in ``[0, 1]``.
    label : str, optional
        Legend label for this voltammogram trace (e.g. scan rate ``"50 mV/s"``).
    n_arrows_per_sweep : int, optional
        Explicit number of directional arrows placed on each sweep segment.
        Overrides the count implied by ``arrows``.
    arrow_positions : array-like of float, optional
        Explicit fractional arc-length positions in ``(0, 1)`` along the trace
        at which to place scan-direction arrows.
    arrow_size : float, default 7.0
        Arrowhead size in points for directional scan arrows.
    show_e_half : bool, default True
        Whether to draw a vertical dashed reference line at the formal midpoint
        potential ``E_1/2 = 0.5 * (E_pa + E_pc)``.
    show_zero_line : bool, default True
        Whether to draw a subtle horizontal zero-current reference line.
    show_summary_badge : bool, default True
        Whether to display an inset summary badge reporting ``E_1/2``,
        ``Delta E_p``, and ``|I_pa / I_pc|``.
    potential_unit : str, default 'V'
        Unit displayed on the potential axis and peak labels (e.g. ``'V'`` or
        ``'mV'``).
    current_unit : str, default 'mA'
        Unit displayed on the current axis (e.g. ``'mA'``, ``'uA'``, or
        ``'mA cm^-2'``).
    reference_electrode : str, optional
        Reference electrode appended to the x-axis label (e.g. ``'Ag/AgCl'``,
        ``'SHE'``, ``'SCE'``, or ``'Fc+/Fc'``), producing ``V vs. Ag/AgCl``.
    label_fontsize : float, optional
        Font size in points for peak callouts and summary badge (default ``8.0``).
    fontsize : float, optional
        Short alias for ``label_fontsize``; takes precedence when provided.
    zorder : int, optional
        Drawing order for the voltammogram trace and annotations.
    legend : bool, str, or None, optional
        Optional legend placement (``True``, ``False``, or location string).
    legend_kw : Mapping or None, optional
        Additional keyword arguments forwarded to the axes legend builder.

    Returns
    -------
    CyclicVoltammetryResult
        TypedDict containing ``'anodic_peak'``, ``'cathodic_peak'``,
        ``'delta_ep'``, ``'e_half'``, ``'peak_current_ratio'``,
        ``'arrows_emitted'``, and ``'convention'``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import cyclic_voltammetry
    >>> e_fwd = np.linspace(-0.20, 0.70, 220)
    >>> e_rev = np.linspace(0.70, -0.20, 220)
    >>> i_fwd = 0.08 + 1.45 * np.exp(-((e_fwd - 0.28) / 0.075) ** 2) - 0.15 * e_fwd
    >>> i_rev = -0.08 - 1.38 * np.exp(-((e_rev - 0.22) / 0.075) ** 2) - 0.15 * e_rev
    >>> potential = np.concatenate([e_fwd, e_rev])
    >>> current = np.concatenate([i_fwd, i_rev])
    >>> fig, ax = plt.subplots(refwidth=4.2)
    >>> res = cyclic_voltammetry(
    ...     ax,
    ...     potential,
    ...     current,
    ...     convention="iupac",
    ...     potential_unit="V",
    ...     current_unit="mA",
    ...     reference_electrode="Ag/AgCl",
    ...     label="Fe(CN)6 3-/4-, 50 mV/s",
    ... )
    >>> fig.save("ferricyanide_cv.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    pot, cur = _coerce_equal_1d(
        potential, current, "potential", "current", data=data, **_REAL_1D_KW
    )

    eff_lw = _coerce_pos(
        lw if lw is not None else (1.8 if linewidth is None else linewidth), "linewidth"
    )
    eff_alpha = _coerce_alpha(alpha)
    eff_arrow_size = _coerce_nonneg(arrow_size, "arrow_size")
    eff_fs = _coerce_pos(
        fontsize
        if fontsize is not None
        else (8.0 if label_fontsize is None else label_fontsize),
        "label_fontsize",
    )

    if isinstance(arrows, bool):
        eff_n_arrows = (
            0
            if not arrows
            else (
                2
                if n_arrows_per_sweep is None
                else _coerce_nonneg_int(n_arrows_per_sweep, "n_arrows_per_sweep")
            )
        )
        allow_pos = arrows
    else:
        arrows_count = _coerce_nonneg_int(arrows, "arrows")
        eff_n_arrows = (
            arrows_count
            if n_arrows_per_sweep is None
            else _coerce_nonneg_int(n_arrows_per_sweep, "n_arrows_per_sweep")
        )
        allow_pos = arrows_count > 0

    eff_arrow_pos = (
        _coerce_1d(arrow_positions, name="arrow_positions")
        if (allow_pos and arrow_positions is not None)
        else None
    )

    res: CyclicVoltammetryResult = handle.add_cyclic_voltammetry(
        axes_id,
        pot,
        cur,
        convention=str(convention),
        cathodic_positive=bool(cathodic_positive),
        color=_coerce_color(color),
        linewidth=eff_lw,
        alpha=eff_alpha,
        label=str(label) if label is not None else None,
        n_arrows_per_sweep=eff_n_arrows,
        arrow_positions=eff_arrow_pos,
        arrow_size=eff_arrow_size,
        annotate_peaks=bool(annotate_peaks),
        show_e_half=bool(show_e_half),
        show_zero_line=bool(show_zero_line),
        show_summary_badge=bool(show_summary_badge),
        potential_unit=str(potential_unit),
        current_unit=str(current_unit),
        reference_electrode=str(reference_electrode)
        if reference_electrode is not None
        else None,
        label_fontsize=eff_fs,
        zorder=int(zorder) if zorder is not None else None,
    )

    if annotate_peaks:
        _polish_cv_peak_labels(ax, axes_id, res, pot)
    if hasattr(ax, "_invert_x"):
        ax._invert_x = res["convention"] == "us"
    if hasattr(ax, "_invert_y"):
        ax._invert_y = False

    _finish_axes_plot(ax, legend, legend_kw)
    return res


def nyquist(
    ax: Axes,
    z_real: ArrayOrColumn,
    z_imag: ArrayOrColumn | None = None,
    *,
    freqs: ArrayOrColumn | None = None,
    frequencies: ArrayOrColumn | None = None,
    label_decades: bool = True,
    annotate_frequencies: bool | None = None,
    data: Any = None,
    negate_imag: bool = True,
    color: ColorLike | None = None,
    linewidth: float | None = None,
    lw: float | None = None,
    markersize: float | None = None,
    ms: float | None = None,
    marker: str = "o",
    alpha: float = 0.95,
    label: str | None = None,
    max_frequency_labels: int = 7,
    frequency_decade_tolerance: float = 0.30,
    fit_randles: bool = False,
    randles_fit_max_z_real: float | None = None,
    fit_color: ColorLike | None = None,
    show_fit_badge: bool = True,
    unit: str = r"$\Omega$",
    label_fontsize: float | None = None,
    fontsize: float | None = None,
    zorder: int | None = None,
    legend: bool | str | None = None,
    legend_kw: Mapping[str, Any] | None = None,
) -> NyquistResult:
    r"""Plot an EIS Nyquist diagram ($-Z''$ vs $Z'$) with forced 1:1 aspect ratio.

    Plots electrochemical impedance spectroscopy (EIS) data in the complex
    impedance plane with equal data aspect ratio (so capacitive arcs remain
    true semicircles), optional frequency decade annotations, and optional
    Randles equivalent-circuit semicircle fitting (``R_s``, ``R_ct``, ``C_dl``).

    Parameters
    ----------
    ax : Axes
        Target Plotato axes to render the Nyquist diagram onto.
    z_real : array-like or str
        Either the 1D real impedance component ``Z'`` (when ``z_imag`` is
        given), a 1D complex impedance array ``Z = Z' + j Z''``, an ``(N, 2)``
        array of ``(Z', Z'')`` pairs, or a column name string resolved against
        ``data``.
    z_imag : array-like, str, or None, optional
        1D imaginary impedance component ``Z''`` matching ``z_real`` (in
        ``unit``). Required when ``z_real`` is real-valued 1D; omit when
        passing complex impedance or an ``(N, 2)`` array in ``z_real``.
    freqs : array-like, str, or None, optional
        1D excitation frequencies in hertz (Hz) matching the impedance arrays,
        used for decade callout labels and ``C_dl`` estimation in Randles fits.
    frequencies : array-like, str, or None, optional
        Long alias for ``freqs``. Specify at most one of ``freqs`` or
        ``frequencies``.
    label_decades : bool, default True
        When ``True`` and frequencies are supplied, annotate points closest to
        integer powers of 10 Hz (e.g. ``10 kHz``, ``1 kHz``, ``100 Hz``).
    annotate_frequencies : bool or None, optional
        Explicit override for ``label_decades``.
    data : DataFrame, Mapping, or None, optional
        Optional tabular container (pandas/Polars DataFrame, PyArrow Table, or
        column dict) used when ``z_real``, ``z_imag``, or ``freqs`` are column
        names.
    negate_imag : bool, default True
        When ``True``, plot ``-Z''`` on the vertical axis so capacitive loops
        appear in the first quadrant per standard EIS convention.
    color : str or sequence of float, optional
        Impedance curve and marker color (hex string, named color, or RGB/RGBA
        tuple).
    linewidth : float, optional
        Connecting line stroke width in points (default ``1.6``).
    lw : float, optional
        Short alias for ``linewidth``; takes precedence when provided.
    markersize : float, optional
        Marker radius/size in points (default ``4.5``).
    ms : float, optional
        Short alias for ``markersize``; takes precedence when provided.
    marker : str, default 'o'
        Marker glyph for impedance frequency points (e.g. ``'o'``, ``'s'``,
        ``'none'``).
    alpha : float, default 0.95
        Curve and marker opacity in ``[0, 1]``.
    label : str, optional
        Legend label for this EIS trace.
    max_frequency_labels : int, default 7
        Maximum number of frequency decade labels annotated along the curve.
    frequency_decade_tolerance : float, default 0.30
        Maximum distance in ``log10(Hz)`` from an exact power of 10 for a
        point to qualify as a decade callout.
    fit_randles : bool, default False
        When ``True``, fit a Randles semicircle to extract ``R_s``, ``R_ct``,
        and (when frequencies are provided) ``C_dl``, overlaying the fitted arc.
    randles_fit_max_z_real : float, optional
        Upper ``Z'`` cutoff (in ``unit``) restricting the Randles semicircle
        fit to the high-frequency kinetic region (excluding low-frequency
        Warburg diffusion tails).
    fit_color : str or sequence of float, optional
        Color for the fitted Randles semicircle overlay.
    show_fit_badge : bool, default True
        Whether to display a summary badge with fitted ``R_s``, ``R_ct``,
        ``C_dl``, and ``R^2`` when ``fit_randles=True``.
    unit : str, default r'$\Omega$'
        Impedance unit string appended to axis labels and fit readouts (e.g.
        ``r'$\Omega$'`` or ``r'$\Omega\,\mathrm{cm}^2$'``).
    label_fontsize : float, optional
        Font size in points for frequency callouts and fit badge (default ``8.0``).
    fontsize : float, optional
        Short alias for ``label_fontsize``; takes precedence when provided.
    zorder : int, optional
        Drawing order for the Nyquist trace.
    legend : bool, str, or None, optional
        Optional legend placement (``True``, ``False``, or location string).
    legend_kw : Mapping or None, optional
        Additional keyword arguments forwarded to the axes legend builder.

    Returns
    -------
    NyquistResult
        TypedDict containing ``'frequency_callouts'`` (list of
        :class:`FrequencyCalloutDict`) and ``'randles_fit'``
        (:class:`RandlesFitDict` or ``None``).

    Raises
    ------
    ValueError
        If both ``freqs`` and ``frequencies`` are supplied, if ``z_imag`` is
        omitted for real 1D ``z_real``, or if array lengths do not match.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import nyquist
    >>> freqs = np.logspace(5, -1, 55)
    >>> omega = 2.0 * np.pi * freqs
    >>> r_s, r_ct, c_dl, sigma_w = 18.0, 140.0, 2.2e-5, 16.0
    >>> z_w = sigma_w * (1.0 - 1j) / np.sqrt(omega)
    >>> z = r_s + 1.0 / (1.0 / (r_ct + z_w) + 1j * omega * c_dl)
    >>> fig, ax = plt.subplots(refwidth=4.0)
    >>> res = nyquist(
    ...     ax,
    ...     z,
    ...     freqs=freqs,
    ...     fit_randles=True,
    ...     randles_fit_max_z_real=155.0,
    ...     label="Randles + Warburg",
    ... )
    >>> fig.save("eis_nyquist_randles.svg")
    """
    handle, axes_id = _resolve_axes(ax)
    if freqs is not None and frequencies is not None:
        raise ValueError("Specify at most one of 'freqs' or 'frequencies'")

    zr, zi = _coerce_impedance_arrays(z_real, z_imag, data=data, allow_real_only=False)
    raw_freqs = freqs if freqs is not None else frequencies
    freq_arr = (
        _coerce_1d(raw_freqs, data=data, name="freqs")
        if raw_freqs is not None
        else None
    )
    if freq_arr is not None and freq_arr.size != zr.size:
        raise ValueError(
            f"freqs must have equal length to impedance data, got {freq_arr.size} and {zr.size}"
        )

    eff_lw = _coerce_pos(
        lw if lw is not None else (1.6 if linewidth is None else linewidth), "linewidth"
    )
    eff_ms = _coerce_nonneg(
        ms if ms is not None else (4.5 if markersize is None else markersize),
        "markersize",
    )
    eff_fs = _coerce_pos(
        fontsize
        if fontsize is not None
        else (8.0 if label_fontsize is None else label_fontsize),
        "label_fontsize",
    )
    eff_max_zr = (
        _coerce_float(randles_fit_max_z_real, "randles_fit_max_z_real")
        if randles_fit_max_z_real is not None
        else None
    )
    eff_annotate = (
        bool(annotate_frequencies)
        if annotate_frequencies is not None
        else bool(label_decades)
    )

    res: NyquistResult = handle.add_nyquist(
        axes_id,
        zr,
        zi,
        frequencies=freq_arr,
        negate_imag=bool(negate_imag),
        color=_coerce_color(color),
        linewidth=eff_lw,
        markersize=eff_ms,
        marker=str(marker),
        alpha=_coerce_alpha(alpha),
        label=str(label) if label is not None else None,
        annotate_frequencies=eff_annotate,
        max_frequency_labels=_coerce_nonneg_int(
            max_frequency_labels, "max_frequency_labels"
        ),
        frequency_decade_tolerance=_coerce_nonneg(
            frequency_decade_tolerance, "frequency_decade_tolerance"
        ),
        fit_randles=bool(fit_randles),
        randles_fit_max_z_real=eff_max_zr,
        fit_color=_coerce_color(fit_color),
        show_fit_badge=bool(show_fit_badge),
        unit=str(unit),
        label_fontsize=eff_fs,
        zorder=int(zorder) if zorder is not None else None,
    )

    if eff_annotate and res["frequency_callouts"]:
        _polish_nyquist_frequency_labels(ax, axes_id, res, zr, zi, bool(negate_imag))
    _finish_axes_plot(ax, legend, legend_kw)
    return res


def bode(
    freqs: ArrayOrColumn,
    z: ArrayOrColumn,
    *,
    fig: Figure | None = None,
    axes: Sequence[Axes] | None = None,
    z_imag: ArrayOrColumn | None = None,
    data: Any = None,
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
    hspace: Any = None,
    title: str | None = None,
    legend: bool | str | None = None,
    legend_kw: Mapping[str, Any] | None = None,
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
        axs_container = axs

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
        fig=out_fig,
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
    data: Any = None,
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
    legend_kw: Mapping[str, Any] | None = None,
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
