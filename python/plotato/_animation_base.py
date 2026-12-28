"""Core frame collection, APNG, GIF, and HTML methods for animations."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np

from ._animation_encode import (
    _coerce_rgba_frame,
    _is_native_figure,
    _render_native_handle_to_rgba,
    _snapshot_native_handle,
)
from ._plotato import encode_animation_apng as _rust_encode_animation_apng
from ._plotato import encode_animation_gif as _rust_encode_animation_gif
from ._plotato import encode_rgba_apng as _rust_encode_rgba_apng
from ._plotato import encode_rgba_gif as _rust_encode_rgba_gif


if TYPE_CHECKING:
    from ._typing_hosts import _BaseAnimationMixinHost as _MixinBase
else:
    _MixinBase = object


class _BaseAnimationCoreMixin(_MixinBase):
    """Mixin providing methods for ``_BaseAnimation``."""

    fig: Any

    interval: float

    repeat: bool

    dpi: float

    backend: str

    loops: int | None

    def _on_render_start(self) -> None:
        return None

    def _frame_count(self) -> int:
        raise NotImplementedError

    def _evaluate_frame_target(self, idx: int) -> Any:
        raise NotImplementedError

    def _render_frame_at(
        self, idx: int, dpi: float, fast: bool, backend: str | None = None
    ) -> np.ndarray:
        target = self._evaluate_frame_target(idx)
        return _coerce_rgba_frame(
            target, dpi=float(dpi), fast=bool(fast), backend=backend
        )

    def _collect_frames_once(
        self,
        *,
        dpi: float,
        fast: bool,
        backend: str | None = None,
        progress_callback: Callable[[int, int], Any] | None = None,
    ) -> tuple[str, list[Any]]:
        """Evaluate every frame callback/source AT MOST ONCE.

        Returns `("handles", list[FigureHandle])` when every frame is a pure native
        Plotato `Figure`, or `("rgba", list[np.ndarray])` if any frame is external or
        already rasterized — seamlessly converting already-collected native snapshots
        without replaying `init_func`, callbacks, or `progress_callback`.
        """
        total = self._frame_count()
        if total <= 0:
            raise ValueError("Cannot render animation with 0 frames")

        self._on_render_start()
        eff_dpi = float(dpi)
        eff_fast = bool(fast)
        handles: list[Any] | None = []
        rgba_frames: list[np.ndarray] = []

        for idx in range(total):
            target = self._evaluate_frame_target(idx)
            if handles is not None:
                if _is_native_figure(target):
                    handles.append(_snapshot_native_handle(target))
                else:
                    # Seamless one-way transition to RGBA mode: convert prior snapshots without replaying callbacks.
                    rgba_frames = [
                        _render_native_handle_to_rgba(
                            h, dpi=eff_dpi, fast=eff_fast, backend=backend
                        )
                        for h in handles
                    ]
                    handles = None
                    rgba_frames.append(
                        _coerce_rgba_frame(
                            target, dpi=eff_dpi, fast=eff_fast, backend=backend
                        )
                    )
            else:
                rgba_frames.append(
                    _coerce_rgba_frame(
                        target, dpi=eff_dpi, fast=eff_fast, backend=backend
                    )
                )
            if progress_callback is not None:
                progress_callback(idx, total)

        if handles is not None:
            return ("handles", handles)
        return ("rgba", rgba_frames)

    def _resolve_fps(self, fps: float | None) -> float:
        if fps is not None:
            val = float(fps)
        elif self.interval > 0:
            val = 1000.0 / float(self.interval)
        else:
            val = 20.0
        if not np.isfinite(val) or val <= 0:
            raise ValueError(f"fps must be positive and finite, got {val}")
        return val

    def _resolve_loops(self, loops: int | None) -> int:
        if loops is not None:
            val = int(loops)
            if val < 0:
                raise ValueError(f"loops must be non-negative, got {loops}")
            return val
        explicit = getattr(self, "loops", None)
        if explicit is not None:
            val = int(explicit)
            if val < 0:
                raise ValueError(f"loops must be non-negative, got {explicit}")
            return val
        return 0 if bool(getattr(self, "repeat", True)) else 1

    def _resolve_backend(self, backend: str | None, fast: bool = True) -> str:
        if backend is not None:
            return str(backend)
        default_b = getattr(self, "backend", None)
        if default_b:
            return str(default_b)
        return "cpu" if fast else "wgpu-quality"

    def _iter_rgba_frames(
        self,
        dpi: float,
        fast: bool,
        progress_callback: Callable[[int, int], Any] | None = None,
        backend: str | None = None,
    ) -> Iterator[np.ndarray]:
        total = self._frame_count()
        self._on_render_start()
        eff_dpi = float(dpi)
        eff_fast = bool(fast)
        for idx in range(total):
            rgba = self._render_frame_at(idx, eff_dpi, eff_fast, backend=backend)
            if progress_callback is not None:
                progress_callback(idx, total)
            yield rgba

    def _render_rgba_frames(
        self,
        dpi: float,
        fast: bool,
        progress_callback: Callable[[int, int], Any] | None = None,
        backend: str | None = None,
    ) -> list[np.ndarray]:
        return list(
            self._iter_rgba_frames(
                dpi=dpi,
                fast=fast,
                progress_callback=progress_callback,
                backend=backend,
            )
        )

    def to_apng_bytes(
        self,
        *,
        fps: float | None = None,
        dpi: float | None = None,
        backend: str | None = None,
        loops: int | None = None,
        fast: bool = True,
    ) -> bytes:
        """Render all frames and encode lossless APNG bytes natively in Rust.

        Parameters
        ----------
        fps : float, optional
            Playback frame rate in frames per second (defaults to the animation's configured rate).
        dpi : float, optional
            Raster resolution in dots per inch (defaults to ``self.dpi``).
        backend : str, optional
            Rendering backend override (for example ``"cpu"`` or ``"wgpu-quality"``).
        loops : int, optional
            Total playback repetitions (``0`` = infinite, ``1`` = play once, ``k >= 2`` = play ``k`` times).
        fast : bool, default True
            Prefer the fast CPU rasterizer when ``backend`` is not explicitly specified.

        Returns
        -------
        bytes
            Encoded lossless Animated PNG (APNG) byte buffer.
        """
        eff_fps = self._resolve_fps(fps)
        eff_dpi = float(dpi) if dpi is not None else float(self.dpi)
        eff_loops = self._resolve_loops(loops)
        eff_backend = self._resolve_backend(backend, fast=fast)
        if self._frame_count() <= 0:
            raise ValueError("Cannot encode APNG with 0 frames")

        kind, payload = self._collect_frames_once(
            dpi=eff_dpi, fast=bool(fast), backend=backend
        )
        if kind == "handles":
            return bytes(
                _rust_encode_animation_apng(
                    payload,
                    dpi=eff_dpi,
                    fps=eff_fps,
                    loops=eff_loops,
                    backend=eff_backend,
                )
            )
        return bytes(_rust_encode_rgba_apng(payload, fps=eff_fps, loops=eff_loops))

    def to_gif_bytes(
        self,
        *,
        fps: float | None = None,
        dpi: float | None = None,
        backend: str | None = None,
        loops: int | None = None,
        fast: bool = True,
    ) -> bytes:
        """Render all frames and encode GIF89a bytes natively in Rust.

        Parameters
        ----------
        fps : float, optional
            Playback frame rate in frames per second (defaults to the animation's configured rate).
        dpi : float, optional
            Raster resolution in dots per inch (defaults to ``self.dpi``).
        backend : str, optional
            Rendering backend override (for example ``"cpu"`` or ``"wgpu-quality"``).
        loops : int, optional
            Total playback repetitions (``0`` = infinite, ``1`` = play once, ``k >= 2`` = play ``k`` times).
        fast : bool, default True
            Prefer the fast CPU rasterizer when ``backend`` is not explicitly specified.

        Returns
        -------
        bytes
            Encoded animated GIF89a byte buffer.
        """
        eff_fps = self._resolve_fps(fps)
        eff_dpi = float(dpi) if dpi is not None else float(self.dpi)
        eff_loops = self._resolve_loops(loops)
        eff_backend = self._resolve_backend(backend, fast=fast)
        if self._frame_count() <= 0:
            raise ValueError("Cannot encode GIF with 0 frames")

        kind, payload = self._collect_frames_once(
            dpi=eff_dpi, fast=bool(fast), backend=backend
        )
        if kind == "handles":
            return bytes(
                _rust_encode_animation_gif(
                    payload,
                    dpi=eff_dpi,
                    fps=eff_fps,
                    loops=eff_loops,
                    backend=eff_backend,
                )
            )
        return bytes(_rust_encode_rgba_gif(payload, fps=eff_fps, loops=eff_loops))

    def save_gif(
        self,
        path: str | os.PathLike[str],
        fps: float | None = 20,
        dpi: float = 150,
        fast: bool = True,
        *,
        loop: int | None = None,
        backend: str | None = None,
    ) -> Path:
        """Render all frames and write an animated GIF89a file via Plotato's native Rust encoder.

        Parameters
        ----------
        path : str or os.PathLike
            Destination ``.gif`` file path (parent directories are created automatically).
        fps : float, optional
            Playback frame rate in frames per second (default ``20``).
        dpi : float, default 150
            Raster resolution in dots per inch for rendered frames.
        fast : bool, default True
            Prefer the fast CPU rasterizer when ``backend`` is omitted.
        loop : int, optional
            Total playback repetitions (``0`` = infinite, ``1`` = play once, ``k >= 2`` = play ``k`` times).
        backend : str, optional
            Explicit rendering backend override (for example ``"cpu"`` or ``"wgpu-quality"``).

        Returns
        -------
        Path
            Resolved filesystem path to the written animated GIF file.
        """
        if self._frame_count() <= 0:
            raise ValueError("Cannot save GIF with 0 frames")
        gif_bytes = self.to_gif_bytes(
            fps=fps,
            dpi=float(dpi),
            backend=backend,
            loops=loop,
            fast=bool(fast),
        )
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(gif_bytes)
        return out

    def to_html(
        self,
        fps: float | None = None,
        dpi: float | None = None,
        fast: bool = True,
    ) -> str:
        """Render a self-contained HTML5 frame player with Play/Pause and scrubber slider.

        Parameters
        ----------
        fps : float, optional
            Playback frame rate in frames per second (defaults to the animation's configured rate).
        dpi : float, optional
            Raster resolution in dots per inch for embedded PNG frames.
        fast : bool, default True
            Use the fast CPU rasterizer when encoding raster frames.

        Returns
        -------
        str
            Complete standalone HTML5 document string containing embedded frames and controls.
        """
        eff_fps = self._resolve_fps(fps)
        eff_dpi = (
            float(dpi)
            if dpi is not None
            else float(getattr(self, "_default_html_dpi", 120.0))
        )
        rgba_frames = self._iter_rgba_frames(dpi=eff_dpi, fast=bool(fast))
        return self._html_from_rgba(rgba_frames, fps=eff_fps)
