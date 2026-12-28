"""Result types, array coercion, and label-polishing helpers for electrochemistry."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeAlias, TypedDict
from .._typing import ArrayLike, DataContainer, DataKeyOrArray

if TYPE_CHECKING:
    from .._typing_protocols import _AxesMixinHost

import numpy as np
import numpy.typing as npt

from ._common import (
    TupleResultMixin,
)
from ._common import (
    coerce_1d_float64 as _common_coerce_1d,
)
from ._common import (
    coerce_equal_1d as _coerce_equal_1d,
)
from ._common import (
    is_missing_scalar as _is_missing_scalar,
)
from ._common import (
    mutate_axes_spec as _mutate_axes_spec,
)
from ._common import (
    raw_to_numpy_array as _common_raw_to_numpy_array,
)
from ._common import (
    unwrap_raw as _unwrap_raw,
)

if TYPE_CHECKING:
    from ..axes import Axes
    from ..figure import AxesGrid, Figure


ArrayLike1D: TypeAlias = Sequence[object] | np.ndarray | Any
ArrayOrColumn: TypeAlias = ArrayLike1D | str
ColorLike: TypeAlias = str | Sequence[float] | np.ndarray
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
    values: DataKeyOrArray,
    *,
    data: ArrayLike | DataContainer | None = None,
    name: str = "values",
) -> npt.NDArray[np.float64]:
    return _common_coerce_1d(values, data=data, name=name, **_REAL_1D_KW)


def _coerce_impedance_arrays(
    z_real: Any,
    z_imag: Any = None,
    *,
    data: ArrayLike | DataContainer | None = None,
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
            np.ascontiguousarray(np.real(arr), dtype=np.float64),
            np.ascontiguousarray(np.imag(arr), dtype=np.float64),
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
    ax: Axes | _AxesMixinHost,
    axes_id: int,
    res: CyclicVoltammetryResult,
    pot: npt.NDArray[np.float64],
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
    ax: Axes | _AxesMixinHost,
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

    def _mutate(ax_spec: dict[str, object]) -> bool:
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
