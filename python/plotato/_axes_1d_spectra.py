"""Table, spectral analysis, correlation, and live streaming methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike, ColorLike, ColorSequence
import numpy as np
from . import plot_types as _plot_types
from ._axes_helpers import (
    Mappable,
    _coerce_single_color,
    _normalize_linestyle_and_dashes,
)

if TYPE_CHECKING:
    from .axes import Axes
    from .streaming import StreamPlot


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _Axes1DSpectraMixin(_MixinBase):
    """Table, spectral analysis, correlation, and live streaming methods for Plotato Axes."""

    def table(self, cellText: Any = None, **kwargs: Any) -> Axes:
        r"""Render a clean tabular summary grid on this axes or in an attached panel.

        Convenience method delegating to :func:`plotato.extra_plots.table`.

        Parameters
        ----------
        cellText : sequence of sequence of Any or None, optional
            2D row-major matrix of cell values rendered as strings inside the
            table grid.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.table`, including
            ``rowLabels``, ``colLabels``, ``cellColours``, ``loc``, and
            ``fontsize``.

        Returns
        -------
        Axes
            The axes (or attached panel axes) containing the rendered table.

        Examples
        --------
        >>> import plotato as plt
        >>> cells = [["0.92", "8.4 ms"], ["0.95", "19.2 ms"]]
        >>> fig, ax = plt.subplots(refwidth=4.2, refheight=2.0)
        >>> ax.table(cellText=cells, rowLabels=["Small", "Large"], colLabels=["F1", "Time"], loc="center")
        >>> ax.format(title="Evaluation Table")
        >>> fig.save("ax_table_eval.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.table(self, cellText=cellText, **kwargs)

    def specgram(self, x: ArrayLike, **kwargs: Any) -> Mappable:
        r"""Compute and plot a short-time Fourier transform (STFT) spectrogram of ``x``.

        Convenience method delegating to :func:`plotato.extra_plots.specgram`.

        Parameters
        ----------
        x : 1D array-like
            Real-valued 1D time-series samples (flattened internally to float64).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.specgram`,
            including ``NFFT``, ``Fs``, ``noverlap``, ``window``, ``cmap``,
            ``mode``, ``scale``, ``vmin``, ``vmax``, and ``colorbar``.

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
        >>> sig = np.sin(2.0 * np.pi * (15.0 + 50.0 * t) * t)
        >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.8)
        >>> ax.specgram(sig, NFFT=128, Fs=fs, noverlap=96, cmap="viridis")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Frequency ($f$, Hz)")
        >>> fig.save("ax_specgram_chirp.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.specgram(self, x, **kwargs)

    def psd(self, x: ArrayLike, **kwargs: Any) -> object:
        r"""Plot the Welch power spectral density (dB) of a 1D signal ``x``.

        Convenience method delegating to :func:`plotato.extra_plots.psd`.

        Parameters
        ----------
        x : 1D array-like
            Real-valued 1D time-series samples (flattened internally to float64).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.psd`, including
            ``NFFT``, ``Fs``, ``noverlap``, ``window``, ``scale_by_freq``,
            ``color``, ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(4)
        >>> fs = 256.0
        >>> t = np.arange(0.0, 4.0, 1.0 / fs)
        >>> sig = np.sin(2.0 * np.pi * 22.0 * t) + 0.35 * rng.normal(size=t.size)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.psd(sig, NFFT=256, Fs=fs, noverlap=128, color="#1d4ed8")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="PSD ($S_{xx}$, dB/Hz)")
        >>> fig.save("ax_psd_signal.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.psd(self, x, **kwargs)

    def csd(self, x: ArrayLike, y: ArrayLike, **kwargs: Any) -> object:
        r"""Plot the Welch cross-spectral density magnitude (dB) between ``x`` and ``y``.

        Convenience method delegating to :func:`plotato.extra_plots.csd`.

        Parameters
        ----------
        x : 1D array-like
            First real-valued 1D time-series signal (flattened to float64).
        y : 1D array-like
            Second real-valued 1D time-series signal aligned with ``x``.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.csd`, including
            ``NFFT``, ``Fs``, ``noverlap``, ``window``, ``scale_by_freq``,
            ``color``, ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(8)
        >>> fs = 256.0
        >>> t = np.arange(0.0, 4.0, 1.0 / fs)
        >>> base = np.sin(2.0 * np.pi * 28.0 * t)
        >>> x = base + 0.3 * rng.normal(size=t.size)
        >>> y = 0.9 * base + 0.3 * rng.normal(size=t.size)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.csd(x, y, NFFT=256, Fs=fs, noverlap=128, color="#0f766e")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="CSD ($|S_{xy}|$, dB/Hz)")
        >>> fig.save("ax_csd_signals.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.csd(self, x, y, **kwargs)

    def cohere(self, x: ArrayLike, y: ArrayLike, **kwargs: Any) -> object:
        r"""Plot the magnitude-squared coherence between two 1D signals ``x`` and ``y``.

        Convenience method delegating to :func:`plotato.extra_plots.cohere`.

        Parameters
        ----------
        x : 1D array-like
            First real-valued 1D time-series signal (flattened to float64).
        y : 1D array-like
            Second real-valued 1D time-series signal aligned with ``x``.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.cohere`, including
            ``NFFT``, ``Fs``, ``noverlap``, ``window``, ``color``,
            ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(9)
        >>> fs = 256.0
        >>> t = np.arange(0.0, 6.0, 1.0 / fs)
        >>> shared = np.sin(2.0 * np.pi * 25.0 * t)
        >>> x = shared + 0.45 * rng.normal(size=t.size)
        >>> y = np.roll(shared, 3) + 0.45 * rng.normal(size=t.size)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.cohere(x, y, NFFT=128, Fs=fs, noverlap=64, color="#7c3aed")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Coherence ($C_{xy}$)")
        >>> fig.save("ax_cohere_signals.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.cohere(self, x, y, **kwargs)

    def acorr(self, x: ArrayLike, **kwargs: Any) -> object:
        r"""Plot the autocorrelation of a 1D signal ``x`` across symmetric lags.

        Convenience method delegating to :func:`plotato.extra_plots.acorr`.

        Parameters
        ----------
        x : 1D array-like
            Real-valued 1D sequence (flattened internally to float64).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.acorr`, including
            ``normed``, ``detrend``, ``usevlines``, ``maxlags``, ``color``,
            ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(14)
        >>> x = np.sin(np.linspace(0.0, 12.0 * np.pi, 180)) + 0.25 * rng.normal(size=180)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.acorr(x, detrend="mean", maxlags=16, color="#0f766e")
        >>> ax.format(xlabel="Lag ($k$)", ylabel="Autocorrelation ($r_k$)")
        >>> fig.save("ax_acorr_signal.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.acorr(self, x, **kwargs)

    def xcorr(self, x: ArrayLike, y: ArrayLike, **kwargs: Any) -> object:
        r"""Plot the cross-correlation between two equal-length 1D signals ``x`` and ``y``.

        Convenience method delegating to :func:`plotato.extra_plots.xcorr`.

        Parameters
        ----------
        x : 1D array-like
            First real-valued 1D input sequence (flattened to float64).
        y : 1D array-like
            Second real-valued 1D input sequence matching the length of ``x``.
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.xcorr`, including
            ``normed``, ``detrend``, ``usevlines``, ``maxlags``, ``color``,
            ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(16)
        >>> u = rng.normal(size=160)
        >>> v = np.roll(u, 5) + 0.35 * rng.normal(size=160)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.xcorr(u, v, detrend="mean", maxlags=15, color="#dc2626")
        >>> ax.format(xlabel="Lag ($k$)", ylabel="Cross-correlation ($r_{xy}$)")
        >>> fig.save("ax_xcorr_signals.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.xcorr(self, x, y, **kwargs)

    def magnitude_spectrum(self, x: ArrayLike, **kwargs: Any) -> object:
        r"""Plot the FFT amplitude (magnitude) spectrum of a 1D signal ``x``.

        Convenience method delegating to
        :func:`plotato.extra_plots.magnitude_spectrum`.

        Parameters
        ----------
        x : 1D array-like
            Real-valued 1D time-series samples (flattened internally to float64).
        **kwargs : Any
            Options forwarded to
            :func:`plotato.extra_plots.magnitude_spectrum`, including ``Fs``,
            ``window``, ``pad_to``, ``sides``, ``color``, ``linewidth``, and
            ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> fs = 200.0
        >>> t = np.arange(0.0, 2.0, 1.0 / fs)
        >>> wave = np.sin(2.0 * np.pi * 16.0 * t) + 0.5 * np.sin(2.0 * np.pi * 44.0 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.magnitude_spectrum(wave, Fs=fs, color="#2563eb")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Magnitude ($|X(f)|$)")
        >>> fig.save("ax_magnitude_spectrum.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.magnitude_spectrum(self, x, **kwargs)

    def phase_spectrum(self, x: ArrayLike, **kwargs: Any) -> object:
        r"""Plot the unwrapped FFT phase spectrum (radians) of a 1D signal ``x``.

        Convenience method delegating to
        :func:`plotato.extra_plots.phase_spectrum`.

        Parameters
        ----------
        x : 1D array-like
            Real-valued 1D time-series samples (flattened internally to float64).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.phase_spectrum`,
            including ``Fs``, ``window``, ``pad_to``, ``sides``, ``color``,
            ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> fs = 200.0
        >>> t = np.arange(0.0, 1.5, 1.0 / fs)
        >>> pulse = np.exp(-10.0 * (t - 0.4) ** 2) * np.cos(2.0 * np.pi * 20.0 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.phase_spectrum(pulse, Fs=fs, color="#0f766e")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Phase ($\\phi$, rad)")
        >>> fig.save("ax_phase_spectrum.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.phase_spectrum(self, x, **kwargs)

    def angle_spectrum(self, x: ArrayLike, **kwargs: Any) -> object:
        r"""Plot the wrapped FFT phase angle spectrum (radians in ``[-pi, pi]``) of ``x``.

        Convenience method delegating to
        :func:`plotato.extra_plots.angle_spectrum`.

        Parameters
        ----------
        x : 1D array-like
            Real-valued 1D time-series samples (flattened internally to float64).
        **kwargs : Any
            Options forwarded to :func:`plotato.extra_plots.angle_spectrum`,
            including ``Fs``, ``window``, ``pad_to``, ``sides``, ``color``,
            ``linewidth``, and ``label``.

        Returns
        -------
        Axes
            This axes for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> fs = 200.0
        >>> t = np.arange(0.0, 1.5, 1.0 / fs)
        >>> pulse = np.exp(-12.0 * (t - 0.3) ** 2) * np.sin(2.0 * np.pi * 24.0 * t)
        >>> fig, ax = plt.subplots(refwidth=4.4, refheight=2.6)
        >>> ax.angle_spectrum(pulse, Fs=fs, color="#b45309")
        >>> ax.format(xlabel="Frequency ($f$, Hz)", ylabel="Angle ($\\theta$, rad)")
        >>> fig.save("ax_angle_spectrum.svg")
        """
        from . import extra_plots as _extra_plots

        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _extra_plots.angle_spectrum(self, x, **kwargs)

    def correlation_to_angle(self, corr: object) -> float | np.ndarray:
        r"""Convert Pearson correlation coefficient(s) in ``[-1, 1]`` to Taylor polar angle(s).

        Computes ``arccos(clip(corr, -1, 1))`` in radians for placing models on
        a Taylor diagram.

        Parameters
        ----------
        corr : float or array-like
            Scalar correlation coefficient or array of correlation coefficients
            (clipped to ``[-1.0, 1.0]`` before applying ``arccos``).

        Returns
        -------
        float or numpy.ndarray
            Corresponding polar angle(s) in radians in ``[0, pi]`` (returns a
            Python ``float`` for scalar input and ``ndarray`` otherwise).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(refwidth=3.6, refheight=2.8)
        >>> r = np.linspace(-0.5, 1.0, 60)
        >>> angles_deg = np.degrees(ax.correlation_to_angle(r))
        >>> ax.plot(r, angles_deg, color="#1d4ed8", linewidth=1.8)
        >>> ax.format(xlabel="Correlation ($r$)", ylabel="Polar angle ($\\theta$, deg)")
        >>> fig.save("ax_correlation_to_angle.svg")
        """
        arr = np.asarray(corr, dtype=np.float64)
        ang = np.arccos(np.clip(arr, -1.0, 1.0))
        if np.isscalar(corr):
            return float(ang.item())
        return ang

    def plot_corr(
        self, correlation: ArrayLike, stddev: ArrayLike, **kwargs: Any
    ) -> Axes:
        r"""Plot ``(correlation, stddev)`` curves or markers on a Taylor diagram axes.

        Convenience method delegating to :func:`plotato.plot_types.plot_corr`.

        Parameters
        ----------
        correlation : float or 1D array-like
            Pearson correlation coefficient(s) in ``[-1, 1]`` matching
            ``stddev``.
        stddev : float or 1D array-like
            Standard deviation value(s) defining radial distance from the
            origin.
        **kwargs : Any
            Line and marker styling forwarded to
            :func:`plotato.plot_types.plot_corr` (such as ``color``,
            ``linestyle``, ``linewidth``, ``marker``, ``markersize``,
            ``label``).

        Returns
        -------
        Axes
            Handle returned by :meth:`plot`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> r = np.array([0.75, 0.84, 0.91, 0.96])
        >>> sd = np.array([1.30, 1.15, 1.04, 0.99])
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> ax.plot_corr(r, sd, color="#0f766e", linestyle="--", marker="o", label="Forecast")
        >>> ax.format(xlabel="Standard deviation ($\\sigma_x$)", ylabel="Standard deviation ($\\sigma_y$)")
        >>> ax.legend(loc="ur")
        >>> fig.save("ax_plot_corr_taylor.svg")
        """
        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _plot_types.plot_corr(self, correlation, stddev, **kwargs)

    def scatter_corr(
        self, correlation: ArrayLike, stddev: ArrayLike, **kwargs: Any
    ) -> Mappable | Axes:
        r"""Scatter ``(correlation, stddev)`` markers on a Taylor diagram axes.

        Convenience method delegating to :func:`plotato.plot_types.scatter_corr`.

        Parameters
        ----------
        correlation : float or 1D array-like
            Pearson correlation coefficient(s) in ``[-1, 1]`` matching
            ``stddev``.
        stddev : float or 1D array-like
            Standard deviation value(s) defining radial distance from the
            origin.
        **kwargs : Any
            Scatter styling and color-mapping arguments forwarded to
            :func:`plotato.plot_types.scatter_corr` (such as ``s``, ``c``,
            ``cmap``, ``vmin``, ``vmax``, ``marker``, ``label``).

        Returns
        -------
        Mappable or _ArtistHandle
            Handle returned by :meth:`scatter`.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> r = np.array([0.72, 0.81, 0.89, 0.94])
        >>> sd = np.array([1.32, 1.18, 1.06, 0.97])
        >>> rmse = np.array([0.85, 0.64, 0.45, 0.31])
        >>> fig, ax = plt.subplots(refwidth=3.8, refheight=3.4)
        >>> ax.scatter_corr(r, sd, s=55.0, c=rmse, cmap="viridis", colorbar="r")
        >>> ax.format(xlabel="Standard deviation ($\\sigma_x$)", ylabel="Standard deviation ($\\sigma_y$)")
        >>> fig.save("ax_scatter_corr_taylor.svg")
        """
        if TYPE_CHECKING:
            self = cast("Axes", self)
        return _plot_types.scatter_corr(self, correlation, stddev, **kwargs)

    def stream_plot(
        self,
        capacity: int = 4096,
        window: float | None = None,
        *,
        channels: int = 1,
        label: str | None = None,
        labels: Sequence[str | None] | None = None,
        color: ColorLike | ColorSequence | None = None,
        colors: Sequence[Any] | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        alpha: float = 1.0,
        autoscale_y: bool = True,
        y_pad: float = 0.08,
        y_hysteresis: float = 0.2,
        ylim: tuple[float, float] | None = None,
        downsample: str = "minmax",
        max_points: int = 2048,
        auto_refresh: bool = False,
        refresh_hz: float = 60.0,
    ) -> StreamPlot:
        r"""Create a fixed-capacity ring-buffer streaming telemetry plot on this axes.

        Pre-allocates a ring buffer of ``capacity`` samples per channel in Rust
        so high-rate streaming updates run with zero heap reallocation, optional
        hysteresis y-autoscaling, and automatic MinMax or LTTB downsampling.

        Parameters
        ----------
        capacity : int, default 4096
            Fixed ring-buffer capacity (samples per channel). Memory is
            pre-allocated once with zero heap reallocation on steady-state pushes.
        window : float or None, optional
            Sliding x-axis window width in data units (for example seconds).
            Pass ``None`` to show all samples currently retained in the ring buffer.
        channels : int, default 1
            Number of synchronized y channels sharing the x ring buffer.
            Automatically inferred from ``labels`` or ``colors`` if longer.
        label : str or None, optional
            Legend label for a single-channel stream.
        labels : sequence of str or None, optional
            Per-channel legend labels for a multi-channel stream.
        color : str, tuple, or None, optional
            Explicit color string or RGB/RGBA tuple for a single-channel stream
            (defaults to the active property cycle).
        colors : sequence of Any or None, optional
            Per-channel explicit colors for a multi-channel stream.
        linewidth : float or None, optional
            Line width in points (defaults to active theme line width).
        lw : float or None, optional
            Short alias for ``linewidth`` in points.
        linestyle : str or None, optional
            Line style specification (for example ``'-'``, ``'--'``, ``':'``).
        ls : str or None, optional
            Short alias for ``linestyle``.
        alpha : float, default 1.0
            Line opacity in ``[0.0, 1.0]``.
        autoscale_y : bool, default True
            Dynamically auto-range the y-axis with padded hysteresis when ``ylim``
            is not fixed.
        y_pad : float, default 0.08
            Fractional padding added above and below visible y bounds.
        y_hysteresis : float, default 0.2
            Hysteresis deadband in ``[0.0, 0.99]`` preventing y-axis jitter on
            small oscillations so unchanged axes skip layout recalculation.
        ylim : tuple of (float, float) or None, optional
            Explicit fixed y-axis limits ``(ymin, ymax)``.
        downsample : {'minmax', 'lttb', 'none'}, default 'minmax'
            Automatic downsampling strategy applied when visible samples exceed
            ``max_points``.
        max_points : int, default 2048
            Vertex budget per channel triggering automatic downsampling.
        auto_refresh : bool, default False
            When ``True`` and a live viewer window is open, rate-limit live
            viewer updates at ``refresh_hz`` directly from ``append`` / ``extend``.
        refresh_hz : float, default 60.0
            Maximum refresh rate in Hz when ``auto_refresh=True``.

        Returns
        -------
        StreamPlot
            Streaming telemetry handle supporting ``append``, ``extend``,
            ``flush``, ``render_rgba``, ``render_png``, ``render_svg``,
            ``frame_delta``, and ``run_loop``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 5.0, 250)
        >>> voltage = np.sin(2.0 * np.pi * 1.4 * t) * np.exp(-0.15 * t)
        >>> fig, ax = plt.subplots(refwidth=4.6, refheight=2.6)
        >>> stream = ax.stream_plot(capacity=1024, window=5.0, color="#0f766e", label="Channel 1")
        >>> stream.extend(t, voltage)
        >>> ax.format(xlabel="Elapsed time ($t$, s)", ylabel="Voltage ($V$, mV)")
        >>> fig.save("ax_stream_plot_telemetry.svg")
        """
        from .streaming import StreamPlot

        eff_lw = linewidth if linewidth is not None else lw
        eff_ls = linestyle if linestyle is not None else ls
        if eff_ls is not None:
            eff_ls, _, _ = _normalize_linestyle_and_dashes(eff_ls)

        norm_labels: list[str | None] | None = None
        if labels is not None:
            norm_labels = [None if lbl is None else str(lbl) for lbl in labels]
        elif label is not None:
            norm_labels = [str(label)]

        norm_colors: list[str | None] | None = None
        if colors is not None:
            norm_colors = [
                None if c is None else _coerce_single_color(c) for c in colors
            ]
        elif color is not None:
            norm_colors = [_coerce_single_color(color)]

        n_channels = max(
            int(channels),
            len(norm_labels) if norm_labels is not None else 0,
            len(norm_colors) if norm_colors is not None else 0,
            1,
        )
        eff_ylim = (float(ylim[0]), float(ylim[1])) if ylim is not None else None

        raw = getattr(self._handle, "_raw", self._handle)
        stream_id = raw.register_stream(
            self._id,
            capacity=int(capacity),
            window=None if window is None else float(window),
            channels=n_channels,
            labels=norm_labels,
            colors=norm_colors,
            linewidth=None if eff_lw is None else float(eff_lw),
            linestyle=eff_ls,
            alpha=float(alpha),
            autoscale_y=bool(autoscale_y),
            y_pad=float(y_pad),
            y_hysteresis=float(y_hysteresis),
            ylim=eff_ylim,
            downsample=str(downsample),
            max_points=int(max_points),
        )
        if self._figure is not None:
            self._figure._has_streams = True
        if TYPE_CHECKING:
            self = cast("Axes", self)
        return StreamPlot(
            self,
            stream_id,
            n_channels,
            auto_refresh=auto_refresh,
            refresh_hz=refresh_hz,
        )
