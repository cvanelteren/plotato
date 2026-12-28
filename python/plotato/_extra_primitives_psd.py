"""Spectrogram, PSD, CSD, and coherence spectral plotting helpers."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING
from ._typing import ArrayLike, ColormapLike

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from .axes import Mappable


def _build_window(nfft: int, window: object = None) -> np.ndarray:
    if window is None:
        if nfft <= 1:
            return np.ones(nfft, dtype=np.float64)
        return 0.5 - 0.5 * np.cos(
            2.0 * np.pi * np.arange(nfft, dtype=np.float64) / float(nfft - 1)
        )
    if callable(window):
        w = np.asarray(window(nfft), dtype=np.float64).ravel()
    else:
        w = np.asarray(window, dtype=np.float64).ravel()
    if w.size != nfft:
        raise ValueError(f"Window length ({w.size}) != NFFT ({nfft})")
    return w


def _welch_csd(
    x: ArrayLike,
    y: ArrayLike,
    *,
    NFFT: int = 256,
    Fs: float = 2.0,
    noverlap: int = 0,
    window: object = None,
    scale_by_freq: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    n = min(xa.size, ya.size)
    if n == 0:
        raise ValueError("Input signal must be non-empty")
    xa = xa[:n] - np.mean(xa[:n])
    ya = ya[:n] - np.mean(ya[:n])

    nfft = max(4, int(NFFT))
    if n < nfft:
        xa = np.pad(xa, (0, nfft - n))
        ya = np.pad(ya, (0, nfft - n))
        n = nfft

    ov = max(0, min(nfft - 1, int(noverlap)))
    step = max(1, nfft - ov)
    win = _build_window(nfft, window)
    win_norm = float(np.sum(win * win))
    if win_norm <= 0.0:
        win_norm = float(nfft)

    starts = list(range(0, n - nfft + 1, step))
    if not starts:
        starts = [0]

    acc = np.zeros(nfft // 2 + 1, dtype=np.complex128)
    for st in starts:
        sx = np.fft.rfft(xa[st : st + nfft] * win)
        sy = np.fft.rfft(ya[st : st + nfft] * win)
        acc += np.conj(sx) * sy
    pxy = acc / float(len(starts))

    if scale_by_freq:
        pxy = pxy / (float(Fs) * win_norm)
    else:
        pxy = pxy / (float(np.sum(win)) ** 2)

    if nfft % 2 == 0:
        pxy[1:-1] *= 2.0
    else:
        pxy[1:] *= 2.0

    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(Fs))
    return freqs, pxy


def specgram(
    ax: Axes,
    x: ArrayLike,
    *,
    NFFT: int = 256,
    Fs: float = 2.0,
    noverlap: int = 128,
    window: object = None,
    cmap: ColormapLike = "Viridis",
    mode: str = "psd",
    scale: str = "dB",
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: bool = True,
    **kwargs: Any,
) -> Mappable:
    r"""Compute and plot a pure-NumPy short-time Fourier transform (STFT) spectrogram.

    Slices a 1D real-valued signal ``x`` into overlapping windowed frames,
    evaluates the one-sided real FFT per frame, and displays time-frequency
    power, magnitude, phase, or angle as a color-mapped 2D image.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to render the spectrogram.
    x : 1D array-like
        Real-valued 1D time-series samples (flattened internally to float64).
    NFFT : int, default 256
        Number of samples per FFT frame (minimum ``4``).
    Fs : float, default 2.0
        Sampling frequency in Hz determining the time and frequency axis units.
    noverlap : int, default 128
        Number of overlapping samples shared by consecutive STFT frames.
    window : array-like, callable, or None, optional
        Window weights of length ``NFFT`` or callable ``(NFFT) -> ndarray``;
        defaults to a Hann window.
    cmap : str or Colormap, default 'Viridis'
        Colormap name or :class:`~plotato.colors.Colormap` for spectrogram
        intensity.
    mode : {'psd', 'magnitude', 'angle', 'phase'}, default 'psd'
        Spectral quantity computed per STFT bin.
    scale : {'dB', 'linear'}, default 'dB'
        Display scale for ``'psd'`` (``10 * log10``) and ``'magnitude'``
        (``20 * log10``) modes.
    vmin : float or None, optional
        Lower color scale limit.
    vmax : float or None, optional
        Upper color scale limit.
    colorbar : bool, default True
        Whether to attach a colorbar alongside the spectrogram.
    **kwargs : Any
        Extra keyword arguments forwarded to ``ax.pcolormesh()`` (such as
        ``alpha``, ``norm``, or ``colorbar_kw``).

    Returns
    -------
    Mappable
        Color-mapping handle for the rendered spectrogram mesh.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> fs = 512.0
    >>> t = np.arange(0.0, 2.0, 1.0 / fs)
    >>> chirp = np.sin(2.0 * np.pi * (20.0 + 45.0 * t) * t)
    >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.8)
    >>> plt.extra_plots.specgram(ax, chirp, NFFT=128, Fs=fs, noverlap=96, cmap="magma")
    >>> ax.format(xlabel="Time ($t$, s)", ylabel="Frequency ($f$, Hz)", title="Linear Chirp STFT")
    >>> fig.save("specgram_linear_chirp.svg")
    """
    xa = np.asarray(x, dtype=np.float64).ravel()
    if xa.size == 0:
        raise ValueError("specgram() requires non-empty input signal")
    nfft = max(4, int(NFFT))
    if xa.size < nfft:
        xa = np.pad(xa, (0, nfft - xa.size))
    ov = max(0, min(nfft - 1, int(noverlap)))
    step = max(1, nfft - ov)
    win = _build_window(nfft, window)
    win_norm = float(np.sum(win * win)) or float(nfft)

    starts = list(range(0, xa.size - nfft + 1, step))
    if not starts:
        starts = [0]

    cols: list[np.ndarray] = []
    for st in starts:
        seg = xa[st : st + nfft] * win
        spec = np.fft.rfft(seg)
        cols.append(spec)
    stft = np.column_stack(cols)

    m_key = str(mode).strip().lower()
    if m_key == "psd":
        mag = (np.abs(stft) ** 2) / (float(Fs) * win_norm)
        if nfft % 2 == 0:
            mag[1:-1, :] *= 2.0
        else:
            mag[1:, :] *= 2.0
        pow_exp = 10.0
    elif m_key == "magnitude":
        mag = np.abs(stft) / max(1e-12, float(np.sum(win)))
        pow_exp = 20.0
    elif m_key == "angle":
        mag = np.angle(stft)
        pow_exp = 0.0
    elif m_key == "phase":
        mag = np.unwrap(np.angle(stft), axis=0)
        pow_exp = 0.0
    else:
        raise ValueError(f"Unknown specgram mode {mode!r}")

    if str(scale).strip().lower() == "db" and pow_exp > 0.0:
        data_2d = pow_exp * np.log10(np.maximum(mag, 1e-18))
    else:
        data_2d = mag

    t_centers = (np.asarray(starts, dtype=np.float64) + 0.5 * nfft) / float(Fs)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(Fs))
    if t_centers.size == 1:
        t_edges = np.array([0.0, float(nfft) / float(Fs)], dtype=np.float64)
    else:
        dt = float(step) / float(Fs)
        t_edges = np.concatenate(
            (
                [t_centers[0] - 0.5 * dt],
                0.5 * (t_centers[:-1] + t_centers[1:]),
                [t_centers[-1] + 0.5 * dt],
            )
        )
    df = freqs[1] - freqs[0] if freqs.size > 1 else 1.0
    f_edges = np.concatenate(
        ([freqs[0] - 0.5 * df], 0.5 * (freqs[:-1] + freqs[1:]), [freqs[-1] + 0.5 * df])
    )

    mappable = ax.pcolormesh(
        t_edges,
        f_edges,
        data_2d,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        colorbar=colorbar,
        **kwargs,
    )
    ax.format(xlabel="Time", ylabel="Frequency")
    return mappable


def psd(
    ax: Axes,
    x: ArrayLike,
    *,
    NFFT: int = 256,
    Fs: float = 2.0,
    noverlap: int = 0,
    window: object = None,
    scale_by_freq: bool = True,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> object:
    r"""Plot the Welch power spectral density (dB) of a 1D signal ``x``.

    Estimates one-sided power spectral density using averaged overlapping
    windowed FFT segments (Welch's method) and plots ``10 * log10(Pxx)`` versus
    frequency.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to plot the PSD curve.
    x : 1D array-like
        Real-valued 1D input signal (mean-removed internally before windowing).
    NFFT : int, default 256
        Segment length in samples for each FFT block.
    Fs : float, default 2.0
        Sampling frequency in Hz.
    noverlap : int, default 0
        Number of overlapping samples between adjacent Welch segments.
    window : array-like, callable, or None, optional
        Window array of length ``NFFT`` or callable ``(NFFT) -> ndarray``;
        defaults to a Hann window.
    scale_by_freq : bool, default True
        If ``True``, normalize PSD in units of power per Hz; otherwise report
        power spectrum per bin.
    color : str or None, optional
        Line stroke color string.
    linewidth : float or None, optional
        Line stroke width in points.
    label : str or None, optional
        Legend label for the PSD curve.
    **kwargs : Any
        Additional keyword arguments forwarded to ``ax.plot()``.

    Returns
    -------
    Axes
        The target axes containing the plotted PSD curve.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(8)
    >>> fs = 256.0
    >>> t = np.arange(0.0, 4.0, 1.0 / fs)
    >>> sig = np.sin(2.0 * np.pi * 18.0 * t) + 0.5 * np.sin(2.0 * np.pi * 52.0 * t) + 0.3 * rng.normal(size=t.size)
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.psd(ax, sig, NFFT=256, Fs=fs, noverlap=128, color="#1d4ed8", label="Sensor")
    >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="PSD ($S_{xx}$, dB/Hz)")
    >>> fig.save("psd_welch_sensor.svg")
    """
    freqs, pxx = _welch_csd(
        x,
        x,
        NFFT=NFFT,
        Fs=Fs,
        noverlap=noverlap,
        window=window,
        scale_by_freq=scale_by_freq,
    )
    pxx_db = 10.0 * np.log10(np.maximum(np.real(pxx), 1e-18))
    ax.plot(freqs, pxx_db, color=color, linewidth=linewidth, label=label, **kwargs)
    ax.format(xlabel="Frequency", ylabel="Power Spectral Density (dB/Hz)")
    return ax


def csd(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    *,
    NFFT: int = 256,
    Fs: float = 2.0,
    noverlap: int = 0,
    window: object = None,
    scale_by_freq: bool = True,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> object:
    r"""Plot the Welch cross-spectral density magnitude (dB) between ``x`` and ``y``.

    Computes the one-sided cross-power spectral density ``Pxy(f)`` via Welch's
    averaged periodogram method and plots ``10 * log10(|Pxy(f)|)`` against
    frequency.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to plot the cross-spectral density.
    x : 1D array-like
        First real-valued 1D time-series signal.
    y : 1D array-like
        Second real-valued 1D time-series signal aligned with ``x``.
    NFFT : int, default 256
        Segment length in samples for each FFT block.
    Fs : float, default 2.0
        Sampling frequency in Hz.
    noverlap : int, default 0
        Number of overlapping samples between adjacent Welch segments.
    window : array-like, callable, or None, optional
        Window weights of length ``NFFT`` or callable ``(NFFT) -> ndarray``;
        defaults to a Hann window.
    scale_by_freq : bool, default True
        If ``True``, express cross-spectral density per unit frequency (Hz).
    color : str or None, optional
        Line stroke color string.
    linewidth : float or None, optional
        Line stroke width in points.
    label : str or None, optional
        Legend label for the CSD curve.
    **kwargs : Any
        Additional keyword arguments forwarded to ``ax.plot()``.

    Returns
    -------
    Axes
        The target axes containing the plotted cross-spectral density.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(12)
    >>> fs = 256.0
    >>> t = np.arange(0.0, 4.0, 1.0 / fs)
    >>> common = np.sin(2.0 * np.pi * 24.0 * t)
    >>> x = common + 0.35 * rng.normal(size=t.size)
    >>> y = 0.8 * common + 0.35 * rng.normal(size=t.size)
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.csd(ax, x, y, NFFT=256, Fs=fs, noverlap=128, color="#0f766e")
    >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="CSD ($|S_{xy}|$, dB/Hz)")
    >>> fig.save("csd_welch_pair.svg")
    """
    freqs, pxy = _welch_csd(
        x,
        y,
        NFFT=NFFT,
        Fs=Fs,
        noverlap=noverlap,
        window=window,
        scale_by_freq=scale_by_freq,
    )
    pxy_db = 10.0 * np.log10(np.maximum(np.abs(pxy), 1e-18))
    ax.plot(freqs, pxy_db, color=color, linewidth=linewidth, label=label, **kwargs)
    ax.format(xlabel="Frequency", ylabel="Cross Spectral Density (dB)")
    return ax


def cohere(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    *,
    NFFT: int = 256,
    Fs: float = 2.0,
    noverlap: int = 0,
    window: object = None,
    color: str | None = None,
    linewidth: float | None = None,
    label: str | None = None,
    **kwargs: Any,
) -> object:
    r"""Plot the magnitude-squared coherence between two 1D signals ``x`` and ``y``.

    Estimates ``C_xy(f) = |P_xy(f)|^2 / (P_xx(f) * P_yy(f))`` in ``[0, 1]``
    using Welch's averaged cross- and auto-spectra.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes on which to plot the coherence spectrum.
    x : 1D array-like
        First real-valued 1D time-series signal.
    y : 1D array-like
        Second real-valued 1D time-series signal aligned with ``x``.
    NFFT : int, default 256
        Segment length in samples per Welch FFT block (automatically capped so
        at least multiple segments are averaged when possible).
    Fs : float, default 2.0
        Sampling frequency in Hz.
    noverlap : int, default 0
        Number of overlapping samples between consecutive Welch blocks.
    window : array-like, callable, or None, optional
        Window weights of length ``NFFT`` or callable ``(NFFT) -> ndarray``;
        defaults to a Hann window.
    color : str or None, optional
        Line stroke color string.
    linewidth : float or None, optional
        Line stroke width in points.
    label : str or None, optional
        Legend label for the coherence curve.
    **kwargs : Any
        Additional keyword arguments forwarded to ``ax.plot()``.

    Returns
    -------
    Axes
        The target axes containing the plotted coherence curve.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(21)
    >>> fs = 256.0
    >>> t = np.arange(0.0, 6.0, 1.0 / fs)
    >>> shared = np.sin(2.0 * np.pi * 30.0 * t)
    >>> ch1 = shared + 0.5 * rng.normal(size=t.size)
    >>> ch2 = np.roll(shared, 4) + 0.5 * rng.normal(size=t.size)
    >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
    >>> plt.extra_plots.cohere(ax, ch1, ch2, NFFT=128, Fs=fs, noverlap=64, color="#7c3aed")
    >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Coherence ($C_{xy}$)")
    >>> fig.save("cohere_two_channels.svg")
    """
    xa = np.asarray(x, dtype=np.float64).ravel()
    nfft_eff = (
        min(int(NFFT), max(8, xa.size // 4)) if xa.size <= int(NFFT) else int(NFFT)
    )
    ov_eff = min(int(noverlap), nfft_eff // 2)
    freqs, pxy = _welch_csd(x, y, NFFT=nfft_eff, Fs=Fs, noverlap=ov_eff, window=window)
    _, pxx = _welch_csd(x, x, NFFT=nfft_eff, Fs=Fs, noverlap=ov_eff, window=window)
    _, pyy = _welch_csd(y, y, NFFT=nfft_eff, Fs=Fs, noverlap=ov_eff, window=window)
    denom = np.maximum(np.real(pxx) * np.real(pyy), 1e-18)
    coh = np.clip((np.abs(pxy) ** 2) / denom, 0.0, 1.0)
    ax.plot(freqs, coh, color=color, linewidth=linewidth, label=label, **kwargs)
    ax.format(xlabel="Frequency", ylabel="Coherence", ylim=(0.0, 1.05))
    return ax
