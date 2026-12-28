"""Native Rust & GPU-accelerated animations (`Animation`, `FuncAnimation`, `ArtistAnimation`, `save_animation`, `save_gif`) for Plotato."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .figure import Figure

import numpy as np

from ._animation_base import _BaseAnimationCoreMixin as _BaseAnimationCoreMixin
from ._animation_embed import _BaseAnimationEmbedMixin as _BaseAnimationEmbedMixin
from ._animation_encode import _coerce_rgba_frame as _coerce_rgba_frame
from ._animation_encode import _is_native_figure as _is_native_figure
from ._animation_encode import (
    _render_native_handle_to_rgba as _render_native_handle_to_rgba,
)
from ._animation_encode import _rgba_to_gif_frame as _rgba_to_gif_frame
from ._animation_encode import _rgba_to_png_b64 as _rgba_to_png_b64
from ._animation_encode import _snapshot_native_handle as _snapshot_native_handle
from ._animation_encode import _stream_rgba_to_ffmpeg as _stream_rgba_to_ffmpeg
from ._animation_encode import _write_gif_from_rgba as _write_gif_from_rgba
from ._animation_encode import (
    _write_gif_from_rgba_pillow as _write_gif_from_rgba_pillow,
)
from ._animation_runtime import _ANIMATION_RUNTIME_JS as _ANIMATION_RUNTIME_JS
from ._animation_runtime import _DEFAULT_VIDEO_CODECS as _DEFAULT_VIDEO_CODECS
from ._animation_runtime import _SAFE_CSS_DIM_RE as _SAFE_CSS_DIM_RE
from ._animation_runtime import _SVG_HREF_REF_RE as _SVG_HREF_REF_RE
from ._animation_runtime import _SVG_ID_ATTR_RE as _SVG_ID_ATTR_RE
from ._animation_runtime import _SVG_URL_REF_RE as _SVG_URL_REF_RE
from ._animation_runtime import _VIDEO_EXTENSIONS as _VIDEO_EXTENSIONS
from ._animation_runtime import _YUV420P_CODECS as _YUV420P_CODECS
from ._animation_runtime import AnimationWidget as AnimationWidget
from ._animation_runtime import _escape_json_for_script as _escape_json_for_script
from ._animation_runtime import _format_anim_css_dim as _format_anim_css_dim
from ._animation_runtime import _scope_svg_ids as _scope_svg_ids
from ._animation_runtime import animation_runtime_js as animation_runtime_js
from ._animation_runtime import animation_script_tag as animation_script_tag
from ._animation_save import _BaseAnimation as _BaseAnimation
from ._animation_save import _BaseAnimationSaveMixin as _BaseAnimationSaveMixin
from ._plotato import encode_animation_gif as _rust_encode_animation_gif


class Animation(_BaseAnimation):
    """High-level native Rust animation container built from a sequence of ``Figure`` objects or RGBA frames.

    ``loops`` specifies total plays (``0`` = infinite, ``1`` = play once, ``k >= 2`` = play ``k`` times).
    When ``loops`` is ``None``, ``repeat=True`` defaults to ``0`` (infinite) and ``repeat=False`` defaults to ``1`` (play once).

    Parameters
    ----------
    frames : iterable of Figure, PIL.Image.Image, ndarray, or callable
        Ordered frame sequence (Plotato figures, RGB/RGBA arrays, Pillow images, or zero-argument frame factories).
    fps : float, default 30.0
        Playback frame rate in frames per second.
    dpi : float, default 144.0
        Default raster resolution in dots per inch when exporting raster animations.
    backend : str, default 'cpu'
        Default rendering backend for native Plotato figure frames.
    loops : int, optional
        Explicit total play count (``0`` = infinite, ``1`` = play once, ``k >= 2`` = play ``k`` times).
    repeat : bool, default True
        Fallback repeat flag used when ``loops`` is ``None``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 2.0 * np.pi, 60)
    >>> frames = []
    >>> for phi in np.linspace(0.0, np.pi, 4):
    ...     fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ...     ax.plot(x, np.sin(x + phi))
    ...     ax.format(xlabel="Phase ($\\theta$)", ylabel="Wave ($y$)")
    ...     frames.append(fig)
    >>> anim = plt.Animation(frames, fps=12.0, dpi=72.0)
    >>> gif_bytes = anim.to_gif_bytes()
    >>> assert gif_bytes[:6] in (b"GIF89a", b"GIF87a")
    """

    def __init__(
        self,
        frames: Iterable[object],
        *,
        fps: float = 30.0,
        dpi: float = 144.0,
        backend: str = "cpu",
        loops: int | None = None,
        repeat: bool = True,
    ) -> None:
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"fps must be positive and finite, got {fps}")
        self.fig = None
        self.frames: list[object] = list(frames)
        self.interval = 1000.0 / float(fps)
        self.dpi = float(dpi)
        self.backend = str(backend)
        self.loops = None if loops is None else int(loops)
        self.repeat = bool(repeat)
        self._default_html_dpi = float(dpi)

    def _frame_count(self) -> int:
        return len(self.frames)

    def _evaluate_frame_target(self, idx: int) -> Any:
        item = self.frames[idx]
        if callable(item) and not hasattr(item, "to_rgba"):
            return item()
        return item


class FuncAnimation(Animation):
    """Frame-based animation driver rendering natively in Rust (parallel CPU ``cpu_direct`` or ``wgpu``).

    Parameters
    ----------
    fig : Figure or None
        Target figure mutated in place by ``func`` (or ``None`` if ``func`` returns a new figure per frame).
    func : callable
        Update function called as ``func(frame, *fargs)`` for each item in ``frames``.
    frames : int or iterable
        Total frame count (iterating ``0 .. frames - 1``) or explicit iterable of frame values.
    interval : float, default 50
        Delay between frames in milliseconds when ``fps`` is not provided.
    fps : float, optional
        Explicit playback frame rate in frames per second (overrides ``interval``).
    init_func : callable, optional
        Optional zero-argument setup hook invoked once at the start of rendering.
    fargs : tuple, default ()
        Extra positional arguments unpacked into every call to ``func``.
    repeat : bool, default True
        Whether playback loops continuously when ``loops`` is ``None``.
    dpi : float, default 150
        Default raster resolution in dots per inch.
    backend : str, default 'cpu'
        Default rendering backend for native Plotato figures.
    loops : int, optional
        Explicit total play count (``0`` = infinite, ``1`` = once, ``k >= 2`` = ``k`` plays).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 2.0 * np.pi, 50)
    >>> def make_frame(step):
    ...     fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ...     ax.plot(x, np.cos(x + 0.5 * step))
    ...     ax.format(xlabel="Angle ($\\theta$)", ylabel="Amplitude ($A$)")
    ...     return fig
    >>> anim = plt.FuncAnimation(None, make_frame, frames=4, fps=10.0, dpi=72.0)
    >>> apng = anim.to_apng_bytes()
    >>> assert apng[1:4] == b"PNG"
    """

    def __init__(
        self,
        fig: Figure,
        func: Callable[..., object],
        frames: int | Iterable[object],
        interval: float = 50,
        *,
        fps: float | None = None,
        init_func: Callable[[], object] | None = None,
        fargs: tuple[object, ...] = (),
        repeat: bool = True,
        dpi: float = 150,
        backend: str = "cpu",
        loops: int | None = None,
    ) -> None:
        if fps is not None:
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"fps must be positive and finite, got {fps}")
            eff_interval = 1000.0 / float(fps)
        else:
            eff_interval = float(interval)
        self.fig = fig
        self.func = func
        self.frames: list[object] = (
            list(range(int(frames)))
            if isinstance(frames, (int, np.integer))
            else list(frames)
        )
        self.interval = eff_interval
        self.init_func = init_func
        self.fargs = tuple(fargs)
        self.repeat = bool(repeat)
        self.dpi = float(dpi)
        self.backend = str(backend)
        self.loops = None if loops is None else int(loops)
        self._default_html_dpi = 120.0

    def _on_render_start(self) -> None:
        if self.init_func is not None:
            self.init_func()

    def _frame_count(self) -> int:
        return len(self.frames)

    def _evaluate_frame_target(self, idx: int) -> Any:
        res = self.func(self.frames[idx], *self.fargs)
        target = res if (res is not None and hasattr(res, "to_rgba")) else self.fig
        if target is None:
            raise ValueError(
                "FuncAnimation requires a Figure or an update function returning a Figure"
            )
        return target


class ArtistAnimation(Animation):
    """Animation driver built from a pre-populated sequence of Figures, RGBA arrays, or callables.

    Parameters
    ----------
    fig : Figure or None
        Fallback figure returned when a callable frame evaluates to ``None``.
    frames_or_figs : iterable of Figure, ndarray, PIL.Image.Image, or callable
        Ordered collection of pre-built frames or zero-argument frame factories.
    interval : float, default 50
        Delay between frames in milliseconds when ``fps`` is not provided.
    fps : float, optional
        Explicit playback frame rate in frames per second (overrides ``interval``).
    repeat : bool, default True
        Whether playback repeats when ``loops`` is ``None``.
    dpi : float, default 120
        Default raster resolution in dots per inch.
    backend : str, default 'cpu'
        Default rendering backend for native Plotato figures.
    loops : int, optional
        Explicit total play count (``0`` = infinite, ``1`` = once, ``k >= 2`` = ``k`` plays).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 4.0, 40)
    >>> figs = []
    >>> for decay in (0.2, 0.5, 0.8):
    ...     fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ...     ax.plot(x, np.exp(-decay * x))
    ...     ax.format(xlabel="Time ($t$)", ylabel="Decay ($y$)")
    ...     figs.append(fig)
    >>> anim = plt.ArtistAnimation(figs[0], figs, fps=8.0, dpi=72.0)
    >>> html_frag = anim.to_embed_html(format="svg")
    >>> assert "plotato-anim-embed" in html_frag
    """

    def __init__(
        self,
        fig: Figure,
        frames_or_figs: Iterable[object],
        *,
        interval: float = 50,
        fps: float | None = None,
        repeat: bool = True,
        dpi: float = 120,
        backend: str = "cpu",
        loops: int | None = None,
    ) -> None:
        if fps is not None:
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"fps must be positive and finite, got {fps}")
            eff_interval = 1000.0 / float(fps)
        else:
            eff_interval = float(interval)
        self.fig = fig
        self.artists: list[object] = list(frames_or_figs)
        self.frames = self.artists
        self.interval = eff_interval
        self.repeat = bool(repeat)
        self.dpi = float(dpi)
        self.backend = str(backend)
        self.loops = None if loops is None else int(loops)
        self._default_html_dpi = float(dpi)

    def _frame_count(self) -> int:
        return len(self.artists)

    def _evaluate_frame_target(self, idx: int) -> Any:
        item = self.artists[idx]
        if callable(item) and not hasattr(item, "to_rgba"):
            res = item()
            target = res if res is not None else self.fig
            if target is None:
                raise ValueError(
                    "ArtistAnimation callable frame returned None without a fallback Figure"
                )
            return target
        return item


def save_animation(
    frames_or_callback: _BaseAnimation | Iterable[object] | Callable[..., object],
    path: str | os.PathLike[str],
    *,
    fps: float | None = None,
    dpi: float | None = None,
    backend: str | None = None,
    loops: int | None = None,
    fig: Figure | None = None,
    frames: int | Iterable[object] | None = None,
    **kwargs: Any,
) -> Path:
    """Save a sequence of ``Figure`` objects, an ``Animation``/``FuncAnimation``, or a frame callback to disk.

    Supports ``.apng``, ``.gif``, ``.html``, ``.mp4``, ``.webm``, ``.mkv``, ``.mov``, and ``.avi``.
    When ``frames_or_callback`` is already an ``Animation`` / ``FuncAnimation`` / ``ArtistAnimation``,
    omitted (``None``) keyword arguments preserve the animation's configured ``fps``, ``dpi``,
    ``backend``, ``loops``, and ``repeat`` settings.

    Parameters
    ----------
    frames_or_callback : _BaseAnimation, iterable, or callable
        Existing animation instance, iterable of figures/RGBA arrays, or update callback ``fn(frame)``.
    path : str or os.PathLike
        Destination output file path (extension selects format).
    fps : float, optional
        Playback frame rate in frames per second (defaults to ``30.0`` for raw iterables/callbacks).
    dpi : float, optional
        Raster resolution in dots per inch (defaults to ``144.0`` for raw iterables/callbacks).
    backend : str, optional
        Rendering backend override (defaults to ``"cpu"`` for raw iterables/callbacks).
    loops : int, optional
        Total play count (``0`` = infinite, ``1`` = once, ``k >= 2`` = ``k`` plays).
    fig : Figure, optional
        Target figure passed to :class:`FuncAnimation` when ``frames_or_callback`` is a callback.
    frames : int or iterable, optional
        Frame count or iterable required when ``frames_or_callback`` is a callback.
    **kwargs : Any
        Additional export options forwarded to :meth:`_BaseAnimation.save` (such as
        ``writer``, ``codec``, ``bitrate``, ``metadata``, and ``progress_callback``).

    Returns
    -------
    Path
        Resolved path to the written animation file.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 2.0 * np.pi, 40)
    >>> def frame_fn(k):
    ...     fig, ax = plt.subplots(figsize=(3.2, 2.0))
    ...     ax.plot(x, np.sin(x + 0.6 * k))
    ...     return fig
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     out = plt.save_animation(frame_fn, Path(tmpdir) / "wave.apng", frames=3, fps=10.0, dpi=72.0)
    ...     assert out.exists() and out.stat().st_size > 0
    """
    if isinstance(frames_or_callback, _BaseAnimation):
        return frames_or_callback.save(
            path,
            fps=fps,
            dpi=dpi,
            backend=backend,
            loops=loops,
            **kwargs,
        )

    eff_fps = 30.0 if fps is None else float(fps)
    eff_dpi = 144.0 if dpi is None else float(dpi)
    eff_backend = "cpu" if backend is None else str(backend)
    eff_loops = 0 if loops is None else int(loops)

    if callable(frames_or_callback):
        if frames is None:
            raise ValueError(
                "save_animation(callback, path, ...) requires `frames` (int or iterable)"
            )
        assert fig is not None
        anim = FuncAnimation(
            fig,
            frames_or_callback,
            frames=frames,
            fps=eff_fps,
            dpi=eff_dpi,
            backend=eff_backend,
            loops=eff_loops,
        )
        return anim.save(path, **kwargs)

    anim = Animation(
        frames_or_callback,
        fps=eff_fps,
        dpi=eff_dpi,
        backend=eff_backend,
        loops=eff_loops,
    )
    return anim.save(path, **kwargs)


def save_gif(
    source: _BaseAnimation | Iterable[Any],
    path: str | os.PathLike[str],
    fps: float | None = 20,
    dpi: float = 150,
    fast: bool = True,
    *,
    loop: int | None = None,
    backend: str | None = None,
) -> Path:
    """Save a ``FuncAnimation``, ``ArtistAnimation``, sequence of ``Figure`` objects, or RGBA frames as an animated GIF.

    Parameters
    ----------
    source : _BaseAnimation or iterable of Figure, PIL.Image.Image, or ndarray
        Animation instance or ordered sequence of figures or RGB/RGBA frames.
    path : str or os.PathLike
        Destination ``.gif`` file path (parent directories are created automatically).
    fps : float, optional
        Playback frame rate in frames per second (default ``20``).
    dpi : float, default 150
        Raster resolution in dots per inch for rendered frames.
    fast : bool, default True
        Prefer the fast CPU rasterizer when ``backend`` is not explicitly specified.
    loop : int, optional
        Total play count (``0`` = infinite, ``1`` = play once, ``k >= 2`` = play ``k`` times).
    backend : str, optional
        Explicit rendering backend override (for example ``"cpu"`` or ``"wgpu-quality"``).

    Returns
    -------
    Path
        Resolved path to the written animated GIF file.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 2.0 * np.pi, 40)
    >>> figs = []
    >>> for k in range(3):
    ...     fig, ax = plt.subplots(figsize=(3.2, 2.0))
    ...     ax.plot(x, np.cos(x + 0.5 * k))
    ...     figs.append(fig)
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     out = plt.save_gif(figs, Path(tmpdir) / "cosine.gif", fps=8.0, dpi=72.0)
    ...     assert out.exists() and out.read_bytes()[:6] in (b"GIF89a", b"GIF87a")
    """
    if isinstance(source, _BaseAnimation):
        return source.save_gif(
            path, fps=fps, dpi=dpi, fast=fast, loop=loop, backend=backend
        )

    eff_fps = 20.0 if fps is None else float(fps)
    eff_loop = 0 if loop is None else int(loop)
    items = list(source)
    if not items:
        raise ValueError("Cannot save GIF with 0 frames")
    if all(_is_native_figure(item) for item in items):
        handles = [_snapshot_native_handle(item) for item in items]
        eff_backend = (
            backend if backend is not None else ("cpu" if fast else "wgpu-quality")
        )
        gif_bytes = _rust_encode_animation_gif(
            handles,
            dpi=float(dpi),
            fps=eff_fps,
            loops=eff_loop,
            backend=eff_backend,
        )
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(gif_bytes)
        return out

    rgba_frames = (
        _coerce_rgba_frame(item, dpi=float(dpi), fast=bool(fast), backend=backend)
        for item in items
    )
    return _write_gif_from_rgba(rgba_frames, path, fps=eff_fps, loop=eff_loop)


__all__ = [
    "Animation",
    "AnimationWidget",
    "FuncAnimation",
    "ArtistAnimation",
    "animation_runtime_js",
    "animation_script_tag",
    "save_animation",
    "save_gif",
]
