"""Zero-allocation ring-buffer streaming telemetry API for Plotato.

Provides :class:`StreamPlot` created via :meth:`plotato.Axes.stream_plot` for
60-120 FPS real-time telemetry plotting, automatic sliding-window auto-ranging
with hysteresis, Min-Max / LTTB downsampling, cached-layout headless frame
rendering, incremental browser delta payloads, and live GPUI viewer updates.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from .axes import Axes
    from .figure import Figure

DownsampleName = Literal["minmax", "lttb", "none"]
LoopRenderMode = Literal["rgba", "png", "svg", "delta", "none"]


@dataclass(frozen=True, slots=True)
class StreamSyncInfo:
    """Result returned by :meth:`StreamPlot.flush`.

    Attributes
    ----------
    updated : bool
        ``True`` if dirty samples were synced into the underlying figure spec.
    layout_dirty : bool
        ``True`` if axis bounds changed and triggered layout invalidation.
    generation : int
        Monotonic stream mutation generation counter.
    """

    updated: bool
    layout_dirty: bool
    generation: int


@dataclass(frozen=True, slots=True)
class StreamLoopStats:
    """Performance summary returned by :meth:`StreamPlot.run_loop`.

    Attributes
    ----------
    frames : int
        Total number of loop iterations processed.
    samples_pushed : int
        Total number of timestamp samples ingested during the loop.
    elapsed_s : float
        Wall-clock duration of the loop in seconds.
    fps : float
        Achieved frame rate (``frames / elapsed_s``).
    layout_solves : int
        Number of figure layout solves performed during the loop.
    """

    frames: int
    samples_pushed: int
    elapsed_s: float
    fps: float
    layout_solves: int


class StreamPlot:
    """Fixed-capacity ring-buffer streaming telemetry controller bound to an :class:`Axes`.

    Construct via :meth:`plotato.Axes.stream_plot`. Steady-state calls to
    :meth:`append` and :meth:`extend` write directly into Rust-managed circular
    buffers with zero heap reallocation (and zero-copy slice access for
    C-contiguous ``float64`` NumPy arrays).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> fig, ax = plt.subplots()
    >>> stream = ax.stream_plot(capacity=4096, window=10.0, label="sensor")
    >>> t = np.linspace(0.0, 2.0, 200)
    >>> stream.extend(t, np.sin(2.0 * np.pi * t))
    >>> frame = stream.render_rgba(dpi=96.0)
    """

    __slots__ = (
        "_axes",
        "_figure",
        "_stream_id",
        "_channels",
        "_auto_refresh",
        "_min_refresh_interval",
        "_last_refresh_time",
    )

    def __init__(
        self,
        axes: Axes,
        stream_id: int,
        channels: int,
        *,
        auto_refresh: bool = False,
        refresh_hz: float = 60.0,
    ) -> None:
        self._axes: Axes = axes
        self._figure: Figure = axes._figure
        self._stream_id: int = int(stream_id)
        self._channels: int = int(channels)
        self._auto_refresh: bool = bool(auto_refresh)
        hz = float(refresh_hz)
        if not np.isfinite(hz) or hz <= 0.0:
            raise ValueError(
                f"refresh_hz must be positive and finite, got {refresh_hz!r}"
            )
        self._min_refresh_interval: float = 1.0 / hz
        self._last_refresh_time: float = 0.0

    @property
    def id(self) -> int:
        """Unique numeric stream identifier within the owning figure."""
        return self._stream_id

    @property
    def axes(self) -> Axes:
        """Target :class:`plotato.Axes` that owns this stream."""
        return self._axes

    @property
    def figure(self) -> Figure:
        """Owning :class:`plotato.Figure`."""
        return self._figure

    @property
    def capacity(self) -> int:
        """Fixed ring-buffer sample capacity per channel."""
        return int(self._raw_handle().stream_capacity(self._stream_id))

    @property
    def channel_count(self) -> int:
        """Number of synchronized Y channels in this stream."""
        return int(self._raw_handle().stream_channel_count(self._stream_id))

    @property
    def generation(self) -> int:
        """Monotonic mutation counter incremented on every push or clear."""
        return int(self._raw_handle().stream_generation(self._stream_id))

    @property
    def total_pushed(self) -> int:
        """Total number of samples pushed since stream creation."""
        return int(self._raw_handle().stream_total_pushed(self._stream_id))

    @property
    def window_bounds(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Current ``((xmin, xmax), (ymin, ymax))`` sliding-window bounds, or ``None`` if empty."""
        return self._raw_handle().stream_window_bounds(self._stream_id)

    @property
    def layout_solve_count(self) -> int:
        """Total figure layout solves executed by streaming frame renders."""
        return int(self._raw_handle().stream_layout_solve_count())

    def __len__(self) -> int:
        return int(self._raw_handle().stream_len(self._stream_id))

    def __repr__(self) -> str:
        return (
            f"StreamPlot(id={self._stream_id}, channels={self._channels}, "
            f"len={len(self)}, capacity={self.capacity})"
        )

    def _raw_handle(self) -> Any:
        handle = self._figure._handle
        return getattr(handle, "_raw", handle)

    def _maybe_auto_refresh(self) -> None:
        if not self._auto_refresh:
            return
        viewer = self._figure._live_viewer
        if viewer is None or not viewer.is_alive():
            return
        now = time.perf_counter()
        if now - self._last_refresh_time >= self._min_refresh_interval:
            self._last_refresh_time = now
            self._figure.refresh()

    def append(
        self,
        x: float,
        y: float | Sequence[float] | np.ndarray,
    ) -> StreamPlot:
        """Push a single timestamp sample into the ring buffer.

        Parameters
        ----------
        x : float
            Sample X coordinate (for example elapsed time in seconds).
        y : float or sequence of float or ndarray
            Scalar Y value for a single-channel stream, or a 1D array/sequence
            of length ``channel_count`` for a multi-channel stream.

        Returns
        -------
        StreamPlot
            This stream instance for method chaining.
        """
        raw = self._raw_handle()
        if self._channels == 1 and np.isscalar(y):
            raw.stream_push(self._stream_id, float(x), float(y))  # type: ignore[arg-type]
        else:
            raw.stream_push_multi(self._stream_id, float(x), y)
        self._maybe_auto_refresh()
        return self

    def extend(
        self,
        xs: Sequence[float] | np.ndarray,
        ys: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    ) -> StreamPlot:
        """Push a batch of samples into the ring buffer.

        C-contiguous ``float64`` NumPy arrays are borrowed zero-copy inside Rust
        with zero intermediate heap allocation.

        Parameters
        ----------
        xs : 1D sequence or ndarray
            Batch of X coordinates of length ``N``.
        ys : 1D or 2D sequence or ndarray
            For single-channel streams, a 1D array/sequence of length ``N``.
            For multi-channel streams, either a 2D array of shape
            ``(channel_count, N)`` (zero-copy when C-contiguous ``float64``)
            or ``(N, channel_count)``, or a sequence of ``channel_count`` 1D
            arrays of length ``N``.

        Returns
        -------
        StreamPlot
            This stream instance for method chaining.
        """
        raw = self._raw_handle()
        if self._channels == 1:
            raw.stream_push_batch(self._stream_id, xs, ys)
        else:
            raw.stream_push_batch_multi(self._stream_id, xs, ys)
        self._maybe_auto_refresh()
        return self

    def clear(self) -> StreamPlot:
        """Clear all buffered samples while retaining pre-allocated ring capacity."""
        self._raw_handle().stream_clear(self._stream_id)
        self._maybe_auto_refresh()
        return self

    def flush(self, *, target_points: int | None = None) -> StreamSyncInfo:
        """Sync dirty stream buffers into the figure spec and update any live viewer.

        Parameters
        ----------
        target_points : int, optional
            Override downsampling point budget for this sync.

        Returns
        -------
        StreamSyncInfo
            Dirty/layout status and current generation counter.
        """
        updated, layout_dirty, generation = self._raw_handle().stream_sync(
            target_points
        )
        if (
            self._figure._live_viewer is not None
            and self._figure._live_viewer.is_alive()
        ):
            self._figure.refresh()
        return StreamSyncInfo(
            updated=bool(updated),
            layout_dirty=bool(layout_dirty),
            generation=int(generation),
        )

    def frame_delta_json(self, *, target_points: int | None = None) -> str:
        """Sync dirty streams and return a JSON ``StreamDeltaBatch`` payload.

        The payload conforms to Plotato's incremental browser embed telemetry
        protocol (``window.__plotatoApplyStreamDelta``).
        """
        return str(self._raw_handle().stream_frame_delta_json(target_points))

    def frame_delta(self, *, target_points: int | None = None) -> dict[str, Any]:
        """Sync dirty streams and return the parsed ``StreamDeltaBatch`` dict."""
        return json.loads(self.frame_delta_json(target_points=target_points))

    def render_rgba(
        self,
        dpi: float | None = None,
        *,
        target_points: int | None = None,
    ) -> np.ndarray:
        """Render the current streaming frame to an ``(H, W, 4)`` uint8 RGBA NumPy array.

        Reuses the cached figure layout when axis bounds are unchanged and runs
        Plotato's direct CPU rasterizer for low-latency headless frame loops.
        """
        if self._figure._guide_queue or self._figure._pending_1d_colorbars:
            self._figure._flush_guide_queue()
            self._raw_handle().stream_invalidate_layout()
        return np.asarray(
            self._raw_handle().stream_render_rgba(dpi, target_points), dtype=np.uint8
        )

    def render_png(
        self,
        dpi: float | None = None,
        *,
        target_points: int | None = None,
    ) -> bytes:
        """Render the current streaming frame to PNG bytes reusing the cached layout."""
        if self._figure._guide_queue or self._figure._pending_1d_colorbars:
            self._figure._flush_guide_queue()
            self._raw_handle().stream_invalidate_layout()
        return bytes(self._raw_handle().stream_render_png(dpi, target_points))

    def render_svg(self, *, target_points: int | None = None) -> str:
        """Render the current streaming frame to SVG reusing the cached layout."""
        if self._figure._guide_queue or self._figure._pending_1d_colorbars:
            self._figure._flush_guide_queue()
            self._raw_handle().stream_invalidate_layout()
        return str(self._raw_handle().stream_render_svg(target_points))

    def snapshot_data(
        self, *, target_points: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the prepared (windowed and downsampled) ``(x, y)`` arrays for this stream.

        For single-channel streams returns ``(x_1d, y_1d)``; for multi-channel
        streams returns ``(x_1d, ys_2d)`` with shape ``(channel_count, len(x_1d))``.
        """
        x_list, ys_list = self._raw_handle().stream_snapshot_data(
            self._stream_id, target_points
        )
        x_arr = np.asarray(x_list, dtype=np.float64)
        if self._channels == 1:
            y_arr = (
                np.asarray(ys_list[0], dtype=np.float64)
                if ys_list
                else np.empty(0, dtype=np.float64)
            )
            return x_arr, y_arr
        return x_arr, np.asarray(ys_list, dtype=np.float64)

    def run_loop(
        self,
        source: Iterable[tuple[Any, Any]] | Callable[[int], tuple[Any, Any] | None],
        *,
        max_frames: int | None = None,
        fps: float | None = None,
        render_mode: LoopRenderMode = "rgba",
        dpi: float | None = None,
        target_points: int | None = None,
        on_frame: Callable[[int, Any], Any] | None = None,
    ) -> StreamLoopStats:
        """Drive a headless or live-viewer telemetry frame loop over ``source``.

        Parameters
        ----------
        source : iterable or callable
            Either an iterable yielding ``(x, y)`` scalar samples or ``(xs, ys)``
            batch tuples, or a callable ``fn(frame_idx) -> (x, y) | None`` where
            returning ``None`` terminates the loop.
        max_frames : int, optional
            Maximum number of frames to process before stopping.
        fps : float, optional
            Optional target frame rate limiter. Pass ``None`` (default) to run
            unthrottled for benchmarking or offline batch rendering.
        render_mode : {'rgba', 'png', 'svg', 'delta', 'none'}, default 'rgba'
            Output produced on each tick and forwarded to ``on_frame(idx, output)``.
        dpi : float, optional
            Resolution for ``'rgba'`` and ``'png'`` frame renders.
        target_points : int, optional
            Optional downsampling budget override per frame.
        on_frame : callable, optional
            Optional callback receiving ``(frame_idx, frame_output)`` each tick.

        Returns
        -------
        StreamLoopStats
            Frame count, sample count, elapsed time, achieved FPS, and layout solve count.
        """
        if fps is not None and (not np.isfinite(fps) or fps <= 0.0):
            raise ValueError(f"fps must be positive and finite, got {fps!r}")
        frame_budget_s = (1.0 / float(fps)) if fps is not None else 0.0
        solves_before = self.layout_solve_count
        pushed_before = self.total_pushed
        frames = 0
        t_start = time.perf_counter()

        def _consume_item(item: tuple[Any, Any]) -> None:
            x_val, y_val = item
            if np.isscalar(x_val):
                self.append(float(x_val), y_val)  # type: ignore[arg-type]
            else:
                self.extend(x_val, y_val)

        def _render_tick(frame_idx: int) -> None:
            out: Any
            if render_mode == "rgba":
                out = self.render_rgba(dpi=dpi, target_points=target_points)
            elif render_mode == "png":
                out = self.render_png(dpi=dpi, target_points=target_points)
            elif render_mode == "svg":
                out = self.render_svg(target_points=target_points)
            elif render_mode == "delta":
                out = self.frame_delta(target_points=target_points)
            elif render_mode == "none":
                out = self.flush(target_points=target_points)
            else:
                raise ValueError(
                    f"unknown render_mode {render_mode!r}; expected 'rgba', 'png', 'svg', 'delta', or 'none'"
                )
            if (
                self._figure._live_viewer is not None
                and self._figure._live_viewer.is_alive()
            ):
                self._figure.refresh()
            if on_frame is not None:
                on_frame(frame_idx, out)

        if callable(source):
            idx = 0
            while max_frames is None or idx < max_frames:
                tick_t0 = time.perf_counter()
                item = source(idx)
                if item is None:
                    break
                _consume_item(item)
                _render_tick(idx)
                frames += 1
                idx += 1
                if frame_budget_s > 0.0:
                    rem = frame_budget_s - (time.perf_counter() - tick_t0)
                    if rem > 0.0:
                        time.sleep(rem)
        else:
            for idx, item in enumerate(source):
                if max_frames is not None and idx >= max_frames:
                    break
                tick_t0 = time.perf_counter()
                _consume_item(item)
                _render_tick(idx)
                frames += 1
                if frame_budget_s > 0.0:
                    rem = frame_budget_s - (time.perf_counter() - tick_t0)
                    if rem > 0.0:
                        time.sleep(rem)

        elapsed_s = max(time.perf_counter() - t_start, 1e-9)
        return StreamLoopStats(
            frames=frames,
            samples_pushed=self.total_pushed - pushed_before,
            elapsed_s=elapsed_s,
            fps=frames / elapsed_s if frames > 0 else 0.0,
            layout_solves=self.layout_solve_count - solves_before,
        )


__all__ = [
    "DownsampleName",
    "LoopRenderMode",
    "StreamLoopStats",
    "StreamPlot",
    "StreamSyncInfo",
]
