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
    potential: float
    current: float
    index: int


class CyclicVoltammetryResult(TypedDict):
    anodic_peak: CvPeakDict | None
    cathodic_peak: CvPeakDict | None
    delta_ep: float | None
    e_half: float | None
    peak_current_ratio: float | None
    arrows_emitted: int
    convention: CvConvention


class FrequencyCalloutDict(TypedDict):
    index: int
    frequency_hz: float
    z_real: float
    neg_z_imag: float
    label: str


class RandlesFitDict(TypedDict):
    r_s: float
    r_ct: float
    c_dl: float | None
    center_x: float
    radius: float
    r_squared: float


class NyquistResult(TypedDict):
    frequency_callouts: list[FrequencyCalloutDict]
    randles_fit: RandlesFitDict | None


class TopAxisTickDict(TypedDict):
    x_position: float
    temp_c: float
    label: str


class ArrheniusResult(TypedDict):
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
    """Result returned by :func:`bode` (supports attribute, dict, and 2-tuple access)."""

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
        return self.fig

    @property
    def axes(self) -> AxesGrid | tuple[Axes, Axes]:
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
    """Plot a cyclic voltammogram ($I$ vs $E$) with scan arrows and redox peak metrics."""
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
    """Plot an EIS Nyquist diagram ($-Z''$ vs $Z'$) with forced 1:1 aspect ratio."""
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
    """Plot a two-panel EIS Bode diagram (magnitude $|Z|$ and phase vs frequency $f$)."""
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
    """Plot an Arrhenius or Eyring kinetics regression against inverse temperature ($1000/T$)."""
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
