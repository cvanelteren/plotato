"""Autocorrelation, cross-correlation, and FFT spectrum plotting helpers."""

from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._extra_helpers import _pick_colors
from ._extra_primitives_psd import _build_window
from ._extra_stats import vlines


def _corr_impl(
    ax: Axes | _AxesMixinHost,
    x: ArrayLike,
    y: ArrayLike,
    *,
    normed: bool = True,
    detrend: object = None,
    usevlines: bool = True,
    maxlags: int | None = 10,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
) -> object:
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size != ya.size:
        raise ValueError(
            f"Correlation inputs must have equal length ({xa.size} != {ya.size})"
        )
    if xa.size == 0:
        raise ValueError("Correlation input must be non-empty")
    if callable(detrend):
        xa = np.asarray(detrend(xa), dtype=np.float64)
        ya = np.asarray(detrend(ya), dtype=np.float64)
    elif detrend == "mean":
        xa = xa - np.mean(xa)
        ya = ya - np.mean(ya)

    corr = np.correlate(xa, ya, mode="full")
    if normed:
        denom = math.sqrt(float(np.sum(xa * xa) * np.sum(ya * ya)))
        if denom > 0.0:
            corr = corr / denom

    n = xa.size
    ml = n - 1 if maxlags is None else min(n - 1, max(0, int(maxlags)))
    lags = np.arange(-ml, ml + 1, dtype=np.float64)
    center = n - 1
    c_slice = corr[center - ml : center + ml + 1]

    col = str(color) if color is not None else _pick_colors(1)[0]
    lw = float(linewidth) if linewidth is not None else 1.4
    if usevlines:
        ax.axhline(0.0, color="#6B7280", linewidth=0.8)
        vlines(
            cast("Axes", ax), lags, 0.0, c_slice, colors=col, linewidth=lw, label=label
        )
        ax.scatter(lags, c_slice, s=16.0, color=col)
    else:
        ax.plot(lags, c_slice, color=col, linewidth=lw, label=label)
    ax.format(xlabel="Lag", ylabel="Correlation")
    return ax


def acorr(
    ax: Axes,
    x: ArrayLike,
    *,
    normed: bool = True,
    detrend: object = None,
    usevlines: bool = True,
    maxlags: int | None = 10,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
) -> object:
    r"""Plot the autocorrelation function of ``x`` across lags ``[-maxlags, +maxlags]``.

    Evaluates discrete lag correlation of ``x`` with itself (optionally
    detrended and normalized so lag ``0`` equals ``1.0``) and renders stems or
    a continuous line.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to plot the autocorrelation.
    x : 1D array-like
        Real-valued 1D input sequence (flattened internally to float64).
    normed : bool, default True
        If ``True``, normalize by total energy ``sum(x^2)`` so zero-lag
        autocorrelation equals ``1.0``.
    detrend : {'mean'}, callable, or None, optional
        Detrending operation applied prior to correlation: ``'mean'`` subtracts
        the sample mean, or pass a callable ``(arr) -> arr``.
    usevlines : bool, default True
        If ``True``, draw vertical stems with tip markers and a zero reference
        line; otherwise draw a connected polyline.
    maxlags : int or None, default 10
        Maximum positive/negative lag to display (``None`` shows all
        ``len(x) - 1`` lags).
    color : str or None, optional
        Stem and marker stroke color.
    linewidth : float or None, optional
        Stem or line stroke width in points.
    label : str or None, optional
        Legend label for the autocorrelation series.

    Returns
    -------
    Axes
        The target axes containing the plotted autocorrelation.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(6)
    >>> n = 200
    >>> ar1 = np.zeros(n)
    >>> for i in range(1, n):
    ...     ar1[i] = 0.78 * ar1[i - 1] + rng.normal()
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.acorr(ax, ar1, detrend="mean", maxlags=15, color="#0f766e")
    >>> ax.format(xlabel="Lag ($k$)", ylabel="Autocorrelation ($r_k$)")
    >>> fig.save("acorr_ar1_process.svg")
    """
    return _corr_impl(
        ax,
        x,
        x,
        normed=normed,
        detrend=detrend,
        usevlines=usevlines,
        maxlags=maxlags,
        color=color,
        linewidth=linewidth,
        label=label,
    )


def xcorr(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    *,
    normed: bool = True,
    detrend: object = None,
    usevlines: bool = True,
    maxlags: int | None = 10,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
) -> object:
    r"""Plot the cross-correlation between ``x`` and ``y`` across ``[-maxlags, +maxlags]``.

    Evaluates lag-shifted inner products between equal-length 1D signals ``x``
    and ``y`` to detect lead/lag relationships and time delays.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to plot the cross-correlation.
    x : 1D array-like
        First real-valued 1D signal (flattened internally to float64).
    y : 1D array-like
        Second real-valued 1D signal of the same length as ``x``.
    normed : bool, default True
        If ``True``, normalize by ``sqrt(sum(x^2) * sum(y^2))`` so values lie
        in ``[-1, 1]``.
    detrend : {'mean'}, callable, or None, optional
        Detrending operation applied to both signals before correlation
        (``'mean'`` or callable ``(arr) -> arr``).
    usevlines : bool, default True
        If ``True``, draw vertical stems with markers and a zero baseline;
        otherwise draw a connected polyline.
    maxlags : int or None, default 10
        Maximum positive/negative lag shown (``None`` shows all lags).
    color : str or None, optional
        Stem and marker stroke color.
    linewidth : float or None, optional
        Stem or line stroke width in points.
    label : str or None, optional
        Legend label for the cross-correlation series.

    Returns
    -------
    Axes
        The target axes containing the plotted cross-correlation.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(15)
    >>> driver = rng.normal(size=180)
    >>> response = np.roll(driver, 4) + 0.4 * rng.normal(size=180)
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.xcorr(ax, driver, response, detrend="mean", maxlags=14, color="#dc2626")
    >>> ax.format(xlabel="Lag ($k$)", ylabel="Cross-correlation ($r_{xy}$)")
    >>> fig.save("xcorr_delayed_response.svg")
    """
    return _corr_impl(
        ax,
        x,
        y,
        normed=normed,
        detrend=detrend,
        usevlines=usevlines,
        maxlags=maxlags,
        color=color,
        linewidth=linewidth,
        label=label,
    )


def _spectrum_fft(
    x: ArrayLike,
    *,
    Fs: float = 2.0,
    window: object = None,
    pad_to: int | None = None,
    sides: str = "default",
) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64).ravel()
    if xa.size == 0:
        raise ValueError("Spectrum input must be non-empty")
    win = _build_window(xa.size, window)
    xw = xa * win
    nfft = int(pad_to) if pad_to is not None and int(pad_to) >= xa.size else xa.size
    win_sum = float(np.sum(win)) or float(xa.size)

    side_key = str(sides).strip().lower()
    if side_key in ("default", "onesided") and np.isrealobj(xa):
        spec = np.fft.rfft(xw, n=nfft) / win_sum
        if nfft % 2 == 0:
            spec[1:-1] *= 2.0
        else:
            spec[1:] *= 2.0
        freqs = np.fft.rfftfreq(nfft, d=1.0 / float(Fs))
    else:
        spec = np.fft.fftshift(np.fft.fft(xw, n=nfft)) / win_sum
        freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / float(Fs)))
    return freqs, spec


def magnitude_spectrum(
    ax: Axes,
    x: ArrayLike,
    *,
    Fs: float = 2.0,
    window: object = None,
    pad_to: int | None = None,
    sides: str = "default",
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> object:
    r"""Plot the FFT amplitude (magnitude) spectrum of a 1D signal ``x``.

    Applies a window function and zero-padding (optional), computes the FFT,
    and plots normalized spectral amplitude versus frequency.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to plot the magnitude spectrum.
    x : 1D array-like
        Real-valued 1D time-series samples (flattened internally to float64).
    Fs : float, default 2.0
        Sampling frequency in Hz determining the frequency axis scale.
    window : array-like, callable, or None, optional
        Window array matching ``len(x)`` or callable ``(N) -> ndarray``;
        defaults to a Hann window.
    pad_to : int or None, optional
        Optional FFT length for zero-padding (increases frequency grid
        interpolation density).
    sides : {'default', 'onesided', 'twosided'}, default 'default'
        Frequency range to display (``'default'`` uses one-sided non-negative
        frequencies for real signals).
    color : str or None, optional
        Line stroke color string.
    linewidth : float or None, optional
        Line stroke width in points.
    label : str or None, optional
        Legend label for the spectrum curve.
    **kwargs : Any
        Additional keyword arguments forwarded to ``ax.plot()``.

    Returns
    -------
    Axes
        The target axes containing the plotted magnitude spectrum.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> fs = 200.0
    >>> t = np.arange(0.0, 2.0, 1.0 / fs)
    >>> wave = 1.2 * np.sin(2.0 * np.pi * 15.0 * t) + 0.6 * np.sin(2.0 * np.pi * 42.0 * t)
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.magnitude_spectrum(ax, wave, Fs=fs, color="#2563eb")
    >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Magnitude ($|X(f)|$)")
    >>> fig.save("magnitude_spectrum_harmonics.svg")
    """
    freqs, spec = _spectrum_fft(x, Fs=Fs, window=window, pad_to=pad_to, sides=sides)
    ax.plot(
        freqs, np.abs(spec), color=color, linewidth=linewidth, label=label, **kwargs
    )
    ax.format(xlabel="Frequency", ylabel="Magnitude")
    return ax


def phase_spectrum(
    ax: Axes,
    x: ArrayLike,
    *,
    Fs: float = 2.0,
    window: object = None,
    pad_to: int | None = None,
    sides: str = "default",
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> object:
    r"""Plot the unwrapped FFT phase spectrum (radians) of a 1D signal ``x``.

    Computes the windowed FFT of ``x`` and plots ``np.unwrap(np.angle(X(f)))``
    versus frequency to reveal continuous phase dispersion and group delay.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to plot the phase spectrum.
    x : 1D array-like
        Real-valued 1D time-series samples (flattened internally to float64).
    Fs : float, default 2.0
        Sampling frequency in Hz.
    window : array-like, callable, or None, optional
        Window array matching ``len(x)`` or callable ``(N) -> ndarray``;
        defaults to a Hann window.
    pad_to : int or None, optional
        Optional FFT length for zero-padding.
    sides : {'default', 'onesided', 'twosided'}, default 'default'
        Whether to show one-sided or two-sided frequencies.
    color : str or None, optional
        Line stroke color string.
    linewidth : float or None, optional
        Line stroke width in points.
    label : str or None, optional
        Legend label for the phase curve.
    **kwargs : Any
        Additional keyword arguments forwarded to ``ax.plot()``.

    Returns
    -------
    Axes
        The target axes containing the plotted unwrapped phase spectrum.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> fs = 200.0
    >>> t = np.arange(0.0, 1.5, 1.0 / fs)
    >>> pulse = np.exp(-12.0 * (t - 0.35) ** 2) * np.cos(2.0 * np.pi * 22.0 * t)
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.phase_spectrum(ax, pulse, Fs=fs, color="#0f766e")
    >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Phase ($\\phi$, rad)")
    >>> fig.save("phase_spectrum_pulse.svg")
    """
    freqs, spec = _spectrum_fft(x, Fs=Fs, window=window, pad_to=pad_to, sides=sides)
    ax.plot(
        freqs,
        np.unwrap(np.angle(spec)),
        color=color,
        linewidth=linewidth,
        label=label,
        **kwargs,
    )
    ax.format(xlabel="Frequency", ylabel="Phase (radians)")
    return ax


def angle_spectrum(
    ax: Axes,
    x: ArrayLike,
    *,
    Fs: float = 2.0,
    window: object = None,
    pad_to: int | None = None,
    sides: str = "default",
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> object:
    r"""Plot the wrapped FFT phase angle spectrum (radians in ``[-pi, pi]``) of ``x``.

    Computes the windowed FFT of ``x`` and plots ``np.angle(X(f))`` without
    phase unwrapping versus frequency.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to plot the angle spectrum.
    x : 1D array-like
        Real-valued 1D time-series samples (flattened internally to float64).
    Fs : float, default 2.0
        Sampling frequency in Hz.
    window : array-like, callable, or None, optional
        Window array matching ``len(x)`` or callable ``(N) -> ndarray``;
        defaults to a Hann window.
    pad_to : int or None, optional
        Optional FFT length for zero-padding.
    sides : {'default', 'onesided', 'twosided'}, default 'default'
        Whether to show one-sided or two-sided frequencies.
    color : str or None, optional
        Line stroke color string.
    linewidth : float or None, optional
        Line stroke width in points.
    label : str or None, optional
        Legend label for the angle spectrum curve.
    **kwargs : Any
        Additional keyword arguments forwarded to ``ax.plot()``.

    Returns
    -------
    Axes
        The target axes containing the plotted angle spectrum.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> fs = 200.0
    >>> t = np.arange(0.0, 1.5, 1.0 / fs)
    >>> pulse = np.exp(-15.0 * (t - 0.25) ** 2) * np.sin(2.0 * np.pi * 18.0 * t)
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.angle_spectrum(ax, pulse, Fs=fs, color="#b45309")
    >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Angle ($\\theta$, rad)")
    >>> fig.save("angle_spectrum_pulse.svg")
    """
    freqs, spec = _spectrum_fft(x, Fs=Fs, window=window, pad_to=pad_to, sides=sides)
    ax.plot(
        freqs, np.angle(spec), color=color, linewidth=linewidth, label=label, **kwargs
    )
    ax.format(xlabel="Frequency", ylabel="Angle (radians)")
    return ax
