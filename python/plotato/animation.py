"""Native Rust & GPU-accelerated animations (`Animation`, `FuncAnimation`, `ArtistAnimation`, `save_animation`, `save_gif`) for Plotato."""

from __future__ import annotations

import base64
import html as _html
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ._plotato import (
    encode_animation_apng as _rust_encode_animation_apng,
    encode_animation_gif as _rust_encode_animation_gif,
    encode_rgba_apng as _rust_encode_rgba_apng,
    encode_rgba_gif as _rust_encode_rgba_gif,
    save_animation_native as _rust_save_animation_native,
    save_rgba_ffmpeg as _rust_save_rgba_ffmpeg,
)

_DEFAULT_VIDEO_CODECS: dict[str, str] = {
    ".mp4": "libx264",
    ".mov": "libx264",
    ".mkv": "libx264",
    ".avi": "libx264",
    ".webm": "libvpx-vp9",
    ".apng": "apng",
}

_YUV420P_CODECS = frozenset(
    {
        "libx264",
        "h264",
        "libx265",
        "hevc",
        "libvpx-vp9",
        "vp9",
        "libvpx",
        "mpeg4",
    }
)

_VIDEO_EXTENSIONS = frozenset(_DEFAULT_VIDEO_CODECS.keys())

_SAFE_CSS_DIM_RE = re.compile(
    r"^(?:auto|inherit|initial|fit-content|max-content|min-content|"
    r"\d+(?:\.\d+)?(?:px|%|em|rem|vw|vh|vmin|vmax|pt|pc|cm|mm|in|ch|ex))$",
    re.IGNORECASE,
)

_SVG_ID_ATTR_RE = re.compile(r'\bid="([^"]+)"')
_SVG_URL_REF_RE = re.compile(r'url\(#([^)\s"\']+?)\)')
_SVG_HREF_REF_RE = re.compile(r'(\b(?:xlink:)?href=")#([^"]+)"')


def _format_anim_css_dim(
    value: float | str | None, *, name: str = "dimension"
) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"Invalid CSS {name}: boolean values are not allowed")
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval) or fval <= 0:
            raise ValueError(
                f"Invalid CSS {name}: must be positive and finite, got {value!r}"
            )
        return f"{fval:g}px"
    s = str(value).strip()
    if not s:
        return None
    if not _SAFE_CSS_DIM_RE.match(s):
        raise ValueError(
            f"Invalid CSS {name} {value!r}; expected a positive number or safe CSS length"
        )
    return s


def _escape_json_for_script(raw_json: str) -> str:
    return (
        raw_json.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _scope_svg_ids(svg_str: str, prefix: str) -> str:
    ids = set(_SVG_ID_ATTR_RE.findall(svg_str))
    if not ids:
        return svg_str

    def _repl_id(match: re.Match[str]) -> str:
        val = match.group(1)
        if val.startswith(prefix):
            return match.group(0)
        return f'id="{prefix}{val}"'

    def _repl_url(match: re.Match[str]) -> str:
        val = match.group(1)
        if val in ids and not val.startswith(prefix):
            return f"url(#{prefix}{val})"
        return match.group(0)

    def _repl_href(match: re.Match[str]) -> str:
        val = match.group(2)
        if val in ids and not val.startswith(prefix):
            return f'{match.group(1)}#{prefix}{val}"'
        return match.group(0)

    out = _SVG_ID_ATTR_RE.sub(_repl_id, svg_str)
    out = _SVG_URL_REF_RE.sub(_repl_url, out)
    out = _SVG_HREF_REF_RE.sub(_repl_href, out)
    return out


_ANIMATION_RUNTIME_JS: str = r"""window.__plotatoInitAnimation = window.__plotatoInitAnimation || function (rootId) {
  let root = null;
  let dataEl = null;
  if (typeof rootId === "string") {
    root = document.getElementById(rootId);
    dataEl = document.getElementById(rootId + "-data") || (root && root.querySelector ? root.querySelector('script[type="application/json"]') : null);
  } else if (rootId && typeof rootId === "object") {
    root = rootId;
    dataEl = root.querySelector ? root.querySelector('script[type="application/json"]') : null;
  }
  if (!root || !dataEl) return null;
  if (root.dataset && root.dataset.plotatoAnimInit === "1") {
    return typeof root.__plotatoAnimDispose === "function" ? root.__plotatoAnimDispose : null;
  }
  if (root.dataset) root.dataset.plotatoAnimInit = "1";

  let cfg;
  try { cfg = JSON.parse(dataEl.textContent || "{}"); } catch (_) { return null; }
  const frames = Array.isArray(cfg.frames) ? cfg.frames : [];
  if (frames.length === 0) return null;

  const format = cfg.format === "svg" ? "svg" : "png";
  const baseFps = (Number.isFinite(cfg.fps) && cfg.fps > 0) ? cfg.fps : 20;
  let loopMode = (cfg.loop_mode === "once" || cfg.loop_mode === "reflect") ? cfg.loop_mode : "loop";
  let speed = 1;
  let idx = 0;
  let direction = 1;
  let playing = !!cfg.autoplay;
  let timerId = null;

  const stage = root.querySelector('[data-mp-anim-stage="1"]');
  const imgEl = root.querySelector('[data-mp-anim-img="1"]');
  const playBtn = root.querySelector('[data-mp-anim-action="play"]');
  const prevBtn = root.querySelector('[data-mp-anim-action="prev"]');
  const nextBtn = root.querySelector('[data-mp-anim-action="next"]');
  const loopBtn = root.querySelector('[data-mp-anim-action="loop-mode"]');
  const slider = root.querySelector('[data-mp-anim-slider="1"]');
  const speedSel = root.querySelector('[data-mp-anim-speed="1"]');
  const counterEl = root.querySelector('[data-mp-anim-counter="1"]');

  function formatLoopLabel(mode) {
    if (mode === "once") return "Once";
    if (mode === "reflect") return "Reflect";
    return "Loop";
  }

  function updateLoopButton() {
    if (!loopBtn) return;
    loopBtn.setAttribute("data-mp-loop-mode", loopMode);
    loopBtn.textContent = formatLoopLabel(loopMode);
  }

  function updatePlayButton() {
    if (!playBtn) return;
    playBtn.textContent = playing ? "Pause" : "Play";
    playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
  }

  function renderFrame(targetIdx) {
    const n = frames.length;
    idx = Math.max(0, Math.min(n - 1, targetIdx));
    if (format === "svg") {
      if (stage) stage.innerHTML = frames[idx];
    } else if (imgEl) {
      imgEl.src = frames[idx];
    }
    if (slider) slider.value = String(idx);
    if (counterEl) {
      const secs = (idx / baseFps).toFixed(2);
      counterEl.textContent = "Frame " + (idx + 1) + " / " + n + " \u00b7 " + secs + "s";
    }
    root.setAttribute("data-mp-current-frame", String(idx));
  }

  function stopTimer() {
    if (timerId !== null) {
      clearInterval(timerId);
      timerId = null;
    }
  }

  function advanceTick() {
    if (root && root.isConnected === false) {
      playing = false;
      stopTimer();
      return;
    }
    const n = frames.length;
    if (n <= 1) {
      playing = false;
      stopTimer();
      updatePlayButton();
      return;
    }
    if (loopMode === "loop") {
      renderFrame((idx + 1) % n);
    } else if (loopMode === "once") {
      if (idx + 1 >= n) {
        playing = false;
        stopTimer();
        updatePlayButton();
        return;
      }
      renderFrame(idx + 1);
    } else {
      // reflect (palindrome)
      let next = idx + direction;
      if (next >= n) {
        direction = -1;
        next = Math.max(0, n - 2);
      } else if (next < 0) {
        direction = 1;
        next = Math.min(n - 1, 1);
      }
      renderFrame(next);
    }
  }

  function startTimer() {
    stopTimer();
    const effFps = Math.max(0.1, baseFps * speed);
    const delayMs = Math.max(10, Math.round(1000 / effFps));
    timerId = setInterval(advanceTick, delayMs);
  }

  function setPlaying(nextPlay) {
    playing = !!nextPlay;
    if (playing) {
      if (loopMode === "once" && idx >= frames.length - 1) {
        renderFrame(0);
      }
      startTimer();
    } else {
      stopTimer();
    }
    updatePlayButton();
  }

  function stepBy(delta) {
    setPlaying(false);
    const n = frames.length;
    if (loopMode === "loop") {
      renderFrame(((idx + delta) % n + n) % n);
    } else {
      renderFrame(Math.max(0, Math.min(n - 1, idx + delta)));
    }
  }

  if (playBtn) {
    playBtn.addEventListener("click", function () {
      setPlaying(!playing);
    });
  }
  if (prevBtn) {
    prevBtn.addEventListener("click", function () {
      stepBy(-1);
    });
  }
  if (nextBtn) {
    nextBtn.addEventListener("click", function () {
      stepBy(1);
    });
  }
  if (loopBtn) {
    loopBtn.addEventListener("click", function () {
      if (loopMode === "loop") loopMode = "once";
      else if (loopMode === "once") loopMode = "reflect";
      else loopMode = "loop";
      direction = 1;
      updateLoopButton();
    });
  }
  if (slider) {
    slider.addEventListener("input", function () {
      setPlaying(false);
      renderFrame(parseInt(slider.value, 10) || 0);
    });
  }
  if (speedSel) {
    speedSel.addEventListener("change", function () {
      const parsed = parseFloat(speedSel.value);
      speed = (Number.isFinite(parsed) && parsed > 0) ? parsed : 1;
      if (playing) startTimer();
    });
  }

  // Scoped keyboard shortcuts on focused player container (zero global document listeners).
  function onRootKeyDown(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target && e.target.tagName === "SELECT") return;
    if (e.key === " " || e.code === "Space") {
      e.preventDefault();
      setPlaying(!playing);
    } else if (e.key === "ArrowLeft") {
      if (e.target === slider) return;
      e.preventDefault();
      stepBy(-1);
    } else if (e.key === "ArrowRight") {
      if (e.target === slider) return;
      e.preventDefault();
      stepBy(1);
    } else if (e.key === "Home") {
      e.preventDefault();
      setPlaying(false);
      renderFrame(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setPlaying(false);
      renderFrame(frames.length - 1);
    }
  }
  root.addEventListener("keydown", onRootKeyDown);

  updateLoopButton();
  renderFrame(0);
  if (playing) {
    startTimer();
  }
  updatePlayButton();

  function dispose() {
    stopTimer();
    root.removeEventListener("keydown", onRootKeyDown);
    if (root.dataset) root.dataset.plotatoAnimInit = "0";
  }
  root.__plotatoAnimDispose = dispose;
  root.__plotatoAnimGoTo = function (frameIndex) {
    setPlaying(false);
    renderFrame(frameIndex);
  };
  return dispose;
};
if (Array.isArray(window.__plotatoAnimQueue)) {
  var aq = window.__plotatoAnimQueue.splice(0);
  for (var ai = 0; ai < aq.length; ai++) {
    window.__plotatoInitAnimation(aq[ai]);
  }
}
"""


def animation_runtime_js() -> str:
    """Return the shared zero-dependency JavaScript runtime defining ``window.__plotatoInitAnimation``.

    Include once on multi-animation web pages when calling ``anim.to_embed_html(include_js=False)``.

    Returns
    -------
    str
        JavaScript source code initializing Plotato's interactive HTML5 frame scrubber player.

    Examples
    --------
    >>> import plotato as plt
    >>> js = plt.animation_runtime_js()
    >>> assert "__plotatoInitAnimation" in js
    """
    return _ANIMATION_RUNTIME_JS


def animation_script_tag() -> str:
    """Return a ready-to-paste ``<script>`` tag containing Plotato's shared animation player JS runtime.

    Returns
    -------
    str
        HTML ``<script>...</script>`` element wrapping :func:`animation_runtime_js`.

    Examples
    --------
    >>> import plotato as plt
    >>> tag = plt.animation_script_tag()
    >>> js = plt.animation_runtime_js()
    >>> assert tag.startswith("<script>") and js.strip() in tag and tag.endswith("</script>")
    """
    return f"<script>\n{_ANIMATION_RUNTIME_JS.strip()}\n</script>"


class AnimationWidget:
    """Self-contained interactive HTML5 frame scrubber display wrapper for notebooks and web apps.

    Parameters
    ----------
    html : str
        Self-contained HTML fragment emitted by ``to_embed_html()`` or ``to_jshtml()``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.animation import AnimationWidget
    >>> x = np.linspace(0.0, 2.0 * np.pi, 40)
    >>> frames = []
    >>> for phase in (0.0, 0.8, 1.6):
    ...     fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ...     ax.plot(x, np.sin(x + phase))
    ...     frames.append(fig)
    >>> widget = plt.Animation(frames, fps=10.0).to_widget(format="svg")
    >>> assert isinstance(widget, AnimationWidget) and "plotato-anim-embed" in widget.html_content
    """

    def __init__(self, html: str) -> None:
        self.html: str = html

    @property
    def html_content(self) -> str:
        """Raw HTML markup string rendered by this interactive animation widget."""
        return self.html

    def _repr_html_(self) -> str:
        return self.html


def _is_native_figure(obj: Any) -> bool:
    return (
        hasattr(obj, "_handle")
        and hasattr(obj, "_flush_guide_queue")
        and hasattr(obj._handle, "clone_handle")
        and not getattr(obj, "_external_slots", None)
    )


def _snapshot_native_handle(fig: Any) -> Any:
    fig._flush_guide_queue()
    return fig._handle.clone_handle()


def _render_native_handle_to_rgba(
    handle: Any, dpi: float, fast: bool, backend: str | None
) -> np.ndarray:
    eff_backend = "cpu" if (backend in (None, "", "cpu", "auto")) else None
    arr = handle.to_rgba(dpi=float(dpi), fast=bool(fast), backend=eff_backend)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _rgba_to_gif_frame(rgba: np.ndarray) -> Image.Image:
    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        img = Image.fromarray(arr, mode="RGBA").convert("RGB")
    elif arr.ndim == 3 and arr.shape[2] == 3:
        img = Image.fromarray(arr, mode="RGB")
    else:
        raise ValueError(
            f"Expected (H, W, 4) RGBA or (H, W, 3) RGB frame, got shape {arr.shape}"
        )
    return img.quantize(
        colors=256,
        method=Image.Quantize.FASTOCTREE,
        dither=Image.Dither.NONE,
    )


def _rgba_to_png_b64(rgba: np.ndarray) -> str:
    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(
            f"Expected (H, W, 4) or (H, W, 3) frame, got shape {arr.shape}"
        )
    mode = "RGBA" if arr.shape[2] == 4 else "RGB"
    img = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=3)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _coerce_rgba_frame(
    frame: Any, dpi: float, fast: bool, backend: str | None = None
) -> np.ndarray:
    """Normalize a Figure, PIL Image, or RGB(A) numpy array into contiguous `(H, W, 4)` uint8 RGBA."""
    if hasattr(frame, "to_rgba"):
        if backend is not None:
            arr = np.asarray(
                frame.to_rgba(dpi=float(dpi), fast=bool(fast), backend=backend),
                dtype=np.uint8,
            )
        else:
            arr = np.asarray(
                frame.to_rgba(dpi=float(dpi), fast=bool(fast)), dtype=np.uint8
            )
    elif isinstance(frame, Image.Image):
        arr = np.asarray(frame.convert("RGBA"), dtype=np.uint8)
    else:
        arr = np.asarray(frame, dtype=np.uint8)

    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(
            f"Expected (H, W, 4) RGBA or (H, W, 3) RGB frame, got shape {arr.shape}"
        )
    if arr.shape[2] == 3:
        alpha = np.full((*arr.shape[:2], 1), 255, dtype=np.uint8)
        arr = np.concatenate((arr, alpha), axis=2)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _write_gif_from_rgba_pillow(
    rgba_frames: Iterable[np.ndarray],
    path: str | os.PathLike[str],
    fps: float = 20,
    loop: int = 0,
) -> Path:
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    pil_frames: list[Image.Image] = []
    for frame in rgba_frames:
        pil_frames.append(_rgba_to_gif_frame(frame))
    if not pil_frames:
        raise ValueError("Cannot save GIF with 0 frames")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, round(1000.0 / float(fps)))
    save_kwargs: dict[str, Any] = {
        "format": "GIF",
        "save_all": True,
        "append_images": pil_frames[1:],
        "duration": duration_ms,
    }
    if int(loop) == 0:
        save_kwargs["loop"] = 0
    elif int(loop) >= 2:
        save_kwargs["loop"] = int(loop) - 1
    pil_frames[0].save(out, **save_kwargs)
    return out


def _write_gif_from_rgba(
    rgba_frames: Iterable[np.ndarray],
    path: str | os.PathLike[str],
    fps: float = 20,
    loop: int = 0,
) -> Path:
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    frames_list = [np.ascontiguousarray(frame, dtype=np.uint8) for frame in rgba_frames]
    if not frames_list:
        raise ValueError("Cannot save GIF with 0 frames")
    gif_bytes = _rust_encode_rgba_gif(frames_list, fps=float(fps), loops=int(loop))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gif_bytes)
    return out


def _stream_rgba_to_ffmpeg(
    rgba_iter: Iterable[np.ndarray],
    out: Path,
    *,
    ffmpeg_bin: str,
    eff_fps: float,
    eff_codec: str,
    bitrate_str: str | None,
    extra_list: list[str],
    total: int | None = None,
    progress_callback: Callable[[int, int], Any] | None = None,
) -> Path:
    it = iter(rgba_iter)
    try:
        frame0 = np.ascontiguousarray(next(it), dtype=np.uint8)
    except StopIteration as exc:
        raise ValueError("Cannot save animation with 0 frames") from exc

    h, w = frame0.shape[:2]
    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{eff_fps:g}",
        "-i",
        "pipe:0",
    ]
    if eff_codec:
        cmd.extend(["-c:v", eff_codec])

    codec_low = eff_codec.lower()
    if codec_low in _YUV420P_CODECS:
        if (w % 2 != 0) or (h % 2 != 0):
            cmd.extend(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
        cmd.extend(["-pix_fmt", "yuv420p"])

    if bitrate_str is not None:
        cmd.extend(["-b:v", bitrate_str])

    if extra_list:
        cmd.extend(extra_list)

    cmd.append(str(out))
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr_file,
        )
        assert proc.stdin is not None

        pipe_error: BaseException | None = None
        try:
            proc.stdin.write(frame0.tobytes())
            if progress_callback is not None and total is not None:
                progress_callback(0, total)
            for idx, frame_i in enumerate(it, start=1):
                arr_i = np.ascontiguousarray(frame_i, dtype=np.uint8)
                if arr_i.shape[:2] != (h, w):
                    raise ValueError(
                        f"Frame {idx} dimensions {arr_i.shape[:2]} do not match frame 0 {(h, w)}"
                    )
                proc.stdin.write(arr_i.tobytes())
                if progress_callback is not None and total is not None:
                    progress_callback(idx, total)
        except BrokenPipeError as exc:
            pipe_error = exc
        except BaseException:
            try:
                proc.stdin.close()
            except OSError:
                pass
            proc.kill()
            proc.wait()
            raise
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

        rc = proc.wait()
        if pipe_error is not None or rc != 0:
            stderr_file.seek(0)
            stderr_text = stderr_file.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"ffmpeg exited with status {rc}"
                + (f": {stderr_text}" if stderr_text else "")
            )
    return out


class _BaseAnimation:
    """Shared rendering, native Rust APNG/GIF/HTML export, and zero-copy ffmpeg streaming driver.

    Playback count semantics (`loops`):
    - `0`: infinite loop (APNG `acTL.num_plays = 0`, GIF `NETSCAPE2.0` infinite)
    - `1` (or `repeat=False` when `loops is None`): play once / no repeat (APNG `num_plays = 1`, GIF no loop extension)
    - `k >= 2`: play `k` total times (APNG `num_plays = k`, GIF `NETSCAPE2.0` repeat count `k - 1`)
    """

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

    def to_embed_html(
        self,
        *,
        include_js: bool = True,
        fps: float | None = None,
        loop: bool | str = True,
        autoplay: bool = False,
        show_speed: bool = True,
        show_frame_counter: bool = True,
        width: float | str | None = None,
        height: float | str | None = None,
        format: str | None = None,
        dpi: float | None = None,
        fast: bool = True,
    ) -> str:
        """Render a self-contained, collision-free interactive HTML5 frame scrubber fragment.

        Features a smooth range scrubber slider, Play/Pause, Step Back/Forward,
        Loop / Once / Reflect (palindrome) playback mode toggle, speed selector
        (0.25x to 4x), frame/timestamp counter, and focused keyboard shortcuts
        (`Space`, `ArrowLeft`, `ArrowRight`, `Home`, `End`) with zero external
        CDN dependencies.

        Parameters
        ----------
        include_js : bool, default True
            Inline the shared `window.__plotatoInitAnimation` runtime. Set ``False``
            when embedding multiple animations on one page and include
            `plotato.animation_script_tag()` once.
        fps : float, optional
            Playback frames per second (defaults to the animation's configured rate).
        loop : bool or {"loop", "once", "reflect"}, default True
            Initial playback loop mode (`True` -> `"loop"`, `False` -> `"once"`,
            or `"reflect"` for palindrome ping-pong playback).
        autoplay : bool, default False
            Start playing automatically when mounted.
        show_speed : bool, default True
            Display the playback speed selector (`0.25x`–`4x`).
        show_frame_counter : bool, default True
            Display the live frame and elapsed-time readout (for example ``Frame 12 / 60 - 0.40s``).
        width, height : int, float, or CSS length str, optional
            Optional container dimensions (e.g. ``640``, ``"100%"``, ``"480px"``).
        format : {"svg", "png"}, optional
            Frame encoding format. Defaults to crisp vector ``"svg"`` when all frames
            are native Plotato ``Figure`` instances, or ``"png"`` for raster/pixel arrays.
        dpi : float, optional
            Raster DPI used when ``format="png"`` (or fallback to raster).
        fast : bool, default True
            Use fast CPU rasterizer when encoding PNG frames.

        Returns
        -------
        str
            Embeddable HTML ``<div>`` fragment with scoped styles, frame payload, and scrubber controls.
        """
        eff_fps = self._resolve_fps(fps)
        eff_dpi = (
            float(dpi)
            if dpi is not None
            else float(getattr(self, "_default_html_dpi", self.dpi))
        )
        if isinstance(loop, bool):
            loop_mode = "loop" if loop else "once"
        else:
            lm = str(loop).strip().lower()
            if lm not in ("loop", "once", "reflect"):
                raise ValueError(
                    f"loop must be bool or one of 'loop', 'once', 'reflect'; got {loop!r}"
                )
            loop_mode = lm

        fmt_norm: str | None = None
        if format is not None:
            fmt_norm = str(format).strip().lower()
            if fmt_norm not in ("svg", "png"):
                raise ValueError(
                    f"format must be None, 'svg', or 'png'; got {format!r}"
                )

        w_css = _format_anim_css_dim(width, name="width")
        h_css = _format_anim_css_dim(height, name="height")

        uid = uuid.uuid4().hex[:12]
        root_id = f"plotato-anim-{uid}"

        kind, payload = self._collect_frames_once(dpi=eff_dpi, fast=bool(fast))
        use_svg = (fmt_norm == "svg") or (fmt_norm is None and kind == "handles")
        if use_svg and kind != "handles":
            raise ValueError(
                "format='svg' requires all animation frames to be native Plotato Figures"
            )

        frame_strings: list[str] = []
        img_w: int | None = None
        img_h: int | None = None
        if use_svg:
            eff_format = "svg"
            for f_idx, handle in enumerate(payload):
                raw_svg = handle.to_svg()
                frame_strings.append(_scope_svg_ids(raw_svg, f"pa-{uid}-f{f_idx}-"))
        else:
            eff_format = "png"
            if kind == "handles":
                rgba_list = [
                    _render_native_handle_to_rgba(
                        h, dpi=eff_dpi, fast=bool(fast), backend=None
                    )
                    for h in payload
                ]
            else:
                rgba_list = payload
            for arr in rgba_list:
                if img_h is None:
                    img_h, img_w = int(arr.shape[0]), int(arr.shape[1])
                frame_strings.append(f"data:image/png;base64,{_rgba_to_png_b64(arr)}")

        n_frames = len(frame_strings)
        if n_frames == 0:
            raise ValueError("Cannot generate embed HTML animation with 0 frames")

        container_styles: list[str] = []
        if w_css is not None:
            container_styles.append(f"width:{w_css}")
        if h_css is not None:
            container_styles.append(f"max-height:{h_css}")
        style_attr = (
            f' style="{_html.escape(";".join(container_styles), quote=True)}"'
            if container_styles
            else ""
        )

        config_json = _escape_json_for_script(
            json.dumps(
                {
                    "format": eff_format,
                    "frames": frame_strings,
                    "fps": eff_fps,
                    "loop_mode": loop_mode,
                    "autoplay": bool(autoplay),
                    "show_frame_counter": bool(show_frame_counter),
                    "width": img_w,
                    "height": img_h,
                }
            )
        )

        if eff_format == "svg":
            stage_inner = frame_strings[0]
        else:
            wh_attr = (
                f' width="{img_w}" height="{img_h}"'
                if (img_w is not None and img_h is not None)
                else ""
            )
            stage_inner = (
                f'<img data-mp-anim-img="1" src="{frame_strings[0]}"{wh_attr}'
                ' alt="Plotato animation frame" />'
            )

        loop_label = (
            "Loop"
            if loop_mode == "loop"
            else ("Once" if loop_mode == "once" else "Reflect")
        )
        speed_html = (
            '<select class="mp-anim-speed" data-mp-anim-speed="1" aria-label="Playback speed">'
            '<option value="0.25">0.25\u00d7</option>'
            '<option value="0.5">0.5\u00d7</option>'
            '<option value="1" selected>1\u00d7</option>'
            '<option value="2">2\u00d7</option>'
            '<option value="4">4\u00d7</option>'
            "</select>"
            if show_speed
            else ""
        )
        counter_html = (
            f'<span class="mp-anim-counter" data-mp-anim-counter="1">'
            f"Frame 1 / {n_frames} \u00b7 0.00s</span>"
            if show_frame_counter
            else ""
        )
        play_label = "Pause" if autoplay else "Play"
        play_pressed = "true" if autoplay else "false"
        root_id_json = _escape_json_for_script(json.dumps(root_id))

        if include_js:
            script_block = (
                "<script>\n"
                "(function(){if(!window.__plotatoInitAnimation){\n"
                f"{_ANIMATION_RUNTIME_JS.strip()}\n"
                f"}}window.__plotatoInitAnimation({root_id_json});}})();\n"
                "</script>"
            )
        else:
            script_block = (
                "<script>"
                f"(function(id){{if(window.__plotatoInitAnimation){{window.__plotatoInitAnimation(id);}}"
                f"else{{(window.__plotatoAnimQueue=window.__plotatoAnimQueue||[]).push(id);}}}})({root_id_json});"
                "</script>"
            )

        return (
            f'<div class="plotato-anim-embed" id="{root_id}" data-mp-anim-root="1" '
            f'data-mp-anim-format="{eff_format}" data-mp-current-frame="0" tabindex="0"{style_attr}>\n'
            f"<style>\n"
            f"#{root_id} {{\n"
            "  display: inline-flex;\n"
            "  flex-direction: column;\n"
            "  gap: 8px;\n"
            "  padding: 10px;\n"
            "  background: #ffffff;\n"
            "  border: 1px solid #d0d7de;\n"
            "  border-radius: 6px;\n"
            '  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;\n'
            "  color: #1f2328;\n"
            "  max-width: 100%;\n"
            "  box-sizing: border-box;\n"
            "  outline: none;\n"
            "}\n"
            f"#{root_id}:focus-visible {{\n"
            "  border-color: #2b5b84;\n"
            "  box-shadow: 0 0 0 2px rgba(43, 91, 132, 0.25);\n"
            "}\n"
            f"#{root_id} .mp-anim-stage {{\n"
            "  display: flex;\n"
            "  justify-content: center;\n"
            "  align-items: center;\n"
            "  overflow: hidden;\n"
            "  border-radius: 3px;\n"
            "}\n"
            f"#{root_id} .mp-anim-stage svg,\n"
            f"#{root_id} .mp-anim-stage img {{\n"
            "  display: block;\n"
            "  max-width: 100%;\n"
            "  height: auto;\n"
            "}\n"
            f"#{root_id} .mp-anim-controls {{\n"
            "  display: flex;\n"
            "  flex-wrap: wrap;\n"
            "  align-items: center;\n"
            "  gap: 6px;\n"
            "  font-size: 12px;\n"
            "}\n"
            f"#{root_id} .mp-anim-btn {{\n"
            "  appearance: none;\n"
            "  padding: 3px 9px;\n"
            "  border: 1px solid #d0d7de;\n"
            "  background: #f7f8fa;\n"
            "  color: #1f2328;\n"
            "  border-radius: 4px;\n"
            "  cursor: pointer;\n"
            "  font-size: 12px;\n"
            "  font-weight: 500;\n"
            "  line-height: 1.4;\n"
            "}\n"
            f"#{root_id} .mp-anim-btn:hover {{\n"
            "  background: #eef2f6;\n"
            "  border-color: #2b5b84;\n"
            "}\n"
            f"#{root_id} .mp-anim-btn-primary {{\n"
            "  background: #2b5b84;\n"
            "  color: #ffffff;\n"
            "  border-color: #2b5b84;\n"
            "  min-width: 58px;\n"
            "}\n"
            f"#{root_id} .mp-anim-btn-primary:hover {{\n"
            "  background: #224a6b;\n"
            "}\n"
            f"#{root_id} .mp-anim-slider {{\n"
            "  flex: 1 1 140px;\n"
            "  min-width: 90px;\n"
            "  cursor: pointer;\n"
            "  accent-color: #2b5b84;\n"
            "}\n"
            f"#{root_id} .mp-anim-speed {{\n"
            "  padding: 2px 6px;\n"
            "  border: 1px solid #d0d7de;\n"
            "  border-radius: 4px;\n"
            "  background: #ffffff;\n"
            "  color: #1f2328;\n"
            "  font-size: 12px;\n"
            "}\n"
            f"#{root_id} .mp-anim-counter {{\n"
            "  font-variant-numeric: tabular-nums;\n"
            "  font-size: 11px;\n"
            "  color: #4b5563;\n"
            "  white-space: nowrap;\n"
            "}\n"
            "</style>\n"
            f'<div class="mp-anim-stage" data-mp-anim-stage="1">{stage_inner}</div>\n'
            '<div class="mp-anim-controls">\n'
            f'  <button type="button" class="mp-anim-btn mp-anim-btn-primary" data-mp-anim-action="play" aria-pressed="{play_pressed}">{play_label}</button>\n'
            '  <button type="button" class="mp-anim-btn" data-mp-anim-action="prev" aria-label="Previous frame" title="Step back (\u2190)">\u25c0</button>\n'
            '  <button type="button" class="mp-anim-btn" data-mp-anim-action="next" aria-label="Next frame" title="Step forward (\u2192)">\u25b6</button>\n'
            f'  <input type="range" class="mp-anim-slider" data-mp-anim-slider="1" min="0" max="{n_frames - 1}" value="0" aria-label="Frame scrubber" />\n'
            f'  <button type="button" class="mp-anim-btn" data-mp-anim-action="loop-mode" data-mp-loop-mode="{loop_mode}" title="Cycle loop mode (Loop / Once / Reflect)">{loop_label}</button>\n'
            f"  {speed_html}\n"
            f"  {counter_html}\n"
            "</div>\n"
            f'<script type="application/json" id="{root_id}-data">{config_json}</script>\n'
            f"{script_block}\n"
            "</div>\n"
        )

    def to_jshtml(
        self,
        *,
        fps: float | None = None,
        loop: bool | str = True,
        autoplay: bool = False,
        show_speed: bool = True,
        show_frame_counter: bool = True,
        width: float | str | None = None,
        height: float | str | None = None,
        format: str | None = None,
        dpi: float | None = None,
        fast: bool = True,
        include_js: bool = True,
    ) -> str:
        """Matplotlib-compatible alias returning the interactive HTML5 frame scrubber player.

        Parameters
        ----------
        fps : float, optional
            Playback frames per second (defaults to the animation's configured rate).
        loop : bool or {'loop', 'once', 'reflect'}, default True
            Initial playback loop mode (``True`` -> ``"loop"``, ``False`` -> ``"once"``,
            or ``"reflect"`` for palindrome ping-pong playback).
        autoplay : bool, default False
            Start playing automatically when mounted in the browser.
        show_speed : bool, default True
            Show the playback speed selector dropdown (``0.25x`` to ``4x``).
        show_frame_counter : bool, default True
            Show the frame index and elapsed-time readout.
        width, height : int, float, or CSS length str, optional
            Optional player container width and maximum height.
        format : {'svg', 'png'}, optional
            Frame encoding format (defaults to ``"svg"`` for native figures, ``"png"`` for rasters).
        dpi : float, optional
            Raster resolution in dots per inch when encoding PNG frames.
        fast : bool, default True
            Use the fast CPU rasterizer when encoding PNG frames.
        include_js : bool, default True
            Inline Plotato's shared animation player JavaScript runtime.

        Returns
        -------
        str
            Embeddable HTML5 interactive animation player fragment.
        """
        return self.to_embed_html(
            include_js=include_js,
            fps=fps,
            loop=loop,
            autoplay=autoplay,
            show_speed=show_speed,
            show_frame_counter=show_frame_counter,
            width=width,
            height=height,
            format=format,
            dpi=dpi,
            fast=fast,
        )

    def to_widget(self, **kwargs: Any) -> AnimationWidget:
        """Return a displayable interactive frame scrubber widget for Jupyter/Marimo.

        Parameters
        ----------
        **kwargs : Any
            Keyword arguments forwarded directly to :meth:`to_embed_html` (such as
            ``fps``, ``loop``, ``autoplay``, ``format``, ``width``, and ``dpi``).

        Returns
        -------
        AnimationWidget
            Rich-display wrapper implementing ``_repr_html_()``.
        """
        return AnimationWidget(self.to_embed_html(**kwargs))

    def _repr_html_(self) -> str:
        """Return an inline base64 APNG preview `<img>` for Jupyter notebooks."""
        eff_dpi = float(getattr(self, "_default_html_dpi", self.dpi))
        apng_bytes = self.to_apng_bytes(dpi=eff_dpi)
        b64 = base64.b64encode(apng_bytes).decode("ascii")
        return (
            f'<img src="data:image/apng;base64,{b64}" '
            'alt="Plotato animation" '
            'style="max-width:100%;height:auto;display:block;" />'
        )

    def save(
        self,
        filename: str | os.PathLike[str],
        *,
        writer: str | None = None,
        fps: float | None = None,
        dpi: float | None = None,
        backend: str | None = None,
        loops: int | None = None,
        codec: str | None = None,
        bitrate: int | str | None = None,
        extra_args: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        progress_callback: Callable[[int, int], Any] | None = None,
        fast: bool = True,
    ) -> Path:
        """Save animation to ``.apng``, ``.gif``, ``.html``, or video (``.mp4``, ``.webm``, ``.mkv``, ``.mov``, ``.avi``).

        Parameters
        ----------
        filename : str or os.PathLike
            Destination output path; the file extension selects the container format.
        writer : {'native', 'rust', 'apng', 'gif', 'pillow', 'html', 'ffmpeg'}, optional
            Explicit encoder override (inferred automatically from ``filename`` when ``None``).
        fps : float, optional
            Playback frame rate in frames per second (defaults to the animation's configured rate).
        dpi : float, optional
            Raster resolution in dots per inch (defaults to ``self.dpi``).
        backend : str, optional
            Rendering backend override (for example ``"cpu"`` or ``"wgpu-quality"``).
        loops : int, optional
            Total playback repetitions (``0`` = infinite, ``1`` = play once, ``k >= 2`` = play ``k`` times).
        codec : str, optional
            Video codec name passed to ``ffmpeg`` (for example ``"libx264"`` or ``"libvpx-vp9"``).
        bitrate : int or str, optional
            Target video bitrate (integer kbps or explicit ``ffmpeg`` string such as ``"4M"``).
        extra_args : sequence of str, optional
            Additional command-line flags appended to the ``ffmpeg`` invocation.
        metadata : Mapping of str to Any, optional
            Key-value container metadata entries written via ``ffmpeg -metadata``.
        progress_callback : callable, optional
            Optional callback ``fn(frame_index, total_frames)`` invoked as each frame is rendered.
        fast : bool, default True
            Prefer the fast CPU rasterizer when ``backend`` is not explicitly specified.

        Returns
        -------
        Path
            Resolved path to the written animation file.
        """
        out = Path(filename)
        ext = out.suffix.lower()
        eff_fps = self._resolve_fps(fps)
        eff_dpi = float(dpi) if dpi is not None else float(self.dpi)
        eff_loops = self._resolve_loops(loops)
        eff_backend = self._resolve_backend(backend, fast=fast)
        writer_norm = writer.strip().lower() if isinstance(writer, str) else None
        if writer_norm is not None and writer_norm not in (
            "ffmpeg",
            "pillow",
            "gif",
            "html",
            "native",
            "rust",
            "apng",
        ):
            raise ValueError(
                f"Unsupported writer {writer!r}; expected None, 'native', 'ffmpeg', 'pillow', 'gif', 'apng', or 'html'"
            )

        total = self._frame_count()
        if total <= 0:
            raise ValueError("Cannot save animation with 0 frames")

        if ext in (".html", ".htm") or writer_norm == "html":
            out.parent.mkdir(parents=True, exist_ok=True)
            rgba_frames = self._iter_rgba_frames(
                dpi=eff_dpi, fast=bool(fast), progress_callback=progress_callback
            )
            html = self._html_from_rgba(rgba_frames, fps=eff_fps)
            out.write_text(html, encoding="utf-8")
            return out

        if ext == ".apng" and writer_norm != "ffmpeg":
            out.parent.mkdir(parents=True, exist_ok=True)
            kind, payload = self._collect_frames_once(
                dpi=eff_dpi,
                fast=bool(fast),
                backend=backend,
                progress_callback=progress_callback,
            )
            if kind == "handles":
                _rust_save_animation_native(
                    payload,
                    str(out),
                    dpi=eff_dpi,
                    fps=eff_fps,
                    loops=eff_loops,
                    backend=eff_backend,
                )
            else:
                out.write_bytes(
                    _rust_encode_rgba_apng(payload, fps=eff_fps, loops=eff_loops)
                )
            return out

        if ext == ".gif" and writer_norm != "ffmpeg":
            if writer_norm == "pillow":
                rgba_frames = self._iter_rgba_frames(
                    dpi=eff_dpi, fast=bool(fast), progress_callback=progress_callback
                )
                return _write_gif_from_rgba_pillow(
                    rgba_frames, out, fps=eff_fps, loop=eff_loops
                )
            out.parent.mkdir(parents=True, exist_ok=True)
            kind, payload = self._collect_frames_once(
                dpi=eff_dpi,
                fast=bool(fast),
                backend=backend,
                progress_callback=progress_callback,
            )
            if kind == "handles":
                _rust_save_animation_native(
                    payload,
                    str(out),
                    dpi=eff_dpi,
                    fps=eff_fps,
                    loops=eff_loops,
                    backend=eff_backend,
                )
            else:
                out.write_bytes(
                    _rust_encode_rgba_gif(payload, fps=eff_fps, loops=eff_loops)
                )
            return out

        if ext not in _VIDEO_EXTENSIONS and writer_norm != "ffmpeg":
            raise ValueError(
                f"Unsupported animation format {ext!r}; supported formats are "
                ".apng, .gif, .html, .mp4, .mkv, .webm, .mov, .avi"
            )

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError(
                "ffmpeg executable not found on PATH; install ffmpeg to export video animations"
            )

        bitrate_str: str | None = None
        if bitrate is not None:
            if isinstance(bitrate, (int, float, np.integer, np.floating)):
                bitrate_str = f"{int(bitrate)}k"
            else:
                bitrate_str = str(bitrate)

        extra_list: list[str] = []
        if metadata is not None:
            for mk, mv in metadata.items():
                extra_list.extend(["-metadata", f"{mk}={mv}"])
        if extra_args is not None:
            extra_list.extend(str(arg) for arg in extra_args)

        eff_codec = (
            str(codec)
            if codec is not None
            else (_DEFAULT_VIDEO_CODECS.get(ext, "gif" if ext == ".gif" else "libx264"))
        )

        # Single-pass frame collection: never replays callbacks on native->external fallback.
        kind, payload = self._collect_frames_once(
            dpi=eff_dpi,
            fast=bool(fast),
            backend=backend,
            progress_callback=progress_callback,
        )
        if kind == "handles":
            out.parent.mkdir(parents=True, exist_ok=True)
            _rust_save_animation_native(
                payload,
                str(out),
                dpi=eff_dpi,
                fps=eff_fps,
                loops=eff_loops,
                backend=eff_backend,
                ffmpeg_bin=ffmpeg_bin,
                codec=str(codec) if codec is not None else None,
                bitrate=bitrate_str,
                extra_args=extra_list or None,
            )
            return out

        return _stream_rgba_to_ffmpeg(
            payload,
            out,
            ffmpeg_bin=ffmpeg_bin,
            eff_fps=eff_fps,
            eff_codec=eff_codec,
            bitrate_str=bitrate_str,
            extra_list=extra_list,
        )

    def _html_from_rgba(self, rgba_frames: Iterable[np.ndarray], fps: float) -> str:
        h = w = 0
        data_urls: list[str] = []
        for frame in rgba_frames:
            if not data_urls:
                h, w = frame.shape[:2]
            data_urls.append(f"data:image/png;base64,{_rgba_to_png_b64(frame)}")
        if not data_urls:
            raise ValueError("Cannot generate HTML animation with 0 frames")
        uid = uuid.uuid4().hex[:10]
        interval_ms = max(1, round(1000.0 / float(fps)))
        frames_json = json.dumps(data_urls)
        n_frames = len(data_urls)
        repeat_js = "true" if bool(getattr(self, "repeat", True)) else "false"

        return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Plotato Animation</title>
<style>
  .mp-anim-{uid} {{
    display: inline-flex;
    flex-direction: column;
    gap: 8px;
    padding: 10px;
    background: #ffffff;
    border: 1px solid #d7dbe0;
    border-radius: 6px;
    font-family: Helvetica, Arial, "DejaVu Sans", sans-serif;
    color: #22252a;
    max-width: 100%;
    box-sizing: border-box;
  }}
  .mp-anim-{uid} img {{
    display: block;
    max-width: 100%;
    height: auto;
    border-radius: 3px;
  }}
  .mp-anim-ctrl-{uid} {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 12px;
  }}
  .mp-anim-btn-{uid} {{
    padding: 4px 12px;
    border: 1px solid #22252a;
    background: #2b5b84;
    color: #ffffff;
    border-radius: 4px;
    cursor: pointer;
    font-size: 12px;
    font-weight: 600;
    min-width: 68px;
  }}
  .mp-anim-slider-{uid} {{
    flex: 1 1 auto;
    cursor: pointer;
    accent-color: #2b5b84;
  }}
  .mp-anim-label-{uid} {{
    font-variant-numeric: tabular-nums;
    min-width: 64px;
    text-align: right;
  }}
</style>
</head>
<body>
<div class="mp-anim-{uid}" id="mp-anim-{uid}">
  <img id="mp-img-{uid}" src="{data_urls[0]}" width="{w}" height="{h}" alt="Plotato animation frame" />
  <div class="mp-anim-ctrl-{uid}">
    <button type="button" class="mp-anim-btn-{uid}" id="mp-btn-{uid}">Pause</button>
    <input type="range" class="mp-anim-slider-{uid}" id="mp-slider-{uid}" min="0" max="{n_frames - 1}" value="0" />
    <span class="mp-anim-label-{uid}" id="mp-lbl-{uid}">1 / {n_frames}</span>
  </div>
</div>
<script>
(function() {{
  const frames = {frames_json};
  const repeat = {repeat_js};
  const img = document.getElementById("mp-img-{uid}");
  const btn = document.getElementById("mp-btn-{uid}");
  const slider = document.getElementById("mp-slider-{uid}");
  const lbl = document.getElementById("mp-lbl-{uid}");
  let idx = 0;
  let playing = true;
  const intervalMs = {interval_ms};

  function showFrame(i) {{
    idx = ((i % frames.length) + frames.length) % frames.length;
    img.src = frames[idx];
    slider.value = String(idx);
    lbl.textContent = (idx + 1) + " / " + frames.length;
  }}

  setInterval(function() {{
    if (playing) {{
      if (!repeat && idx + 1 >= frames.length) {{
        playing = false;
        btn.textContent = "Play";
        return;
      }}
      showFrame(idx + 1);
    }}
  }}, intervalMs);

  btn.addEventListener("click", function() {{
    if (!playing && !repeat && idx + 1 >= frames.length) {{
      showFrame(0);
    }}
    playing = !playing;
    btn.textContent = playing ? "Pause" : "Play";
  }});

  slider.addEventListener("input", function() {{
    playing = false;
    btn.textContent = "Play";
    showFrame(parseInt(slider.value, 10) || 0);
  }});
}})();
</script>
</body>
</html>
"""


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
        frames: Iterable[Any],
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
        self.frames: list[Any] = list(frames)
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
        fig: Any,
        func: Callable[..., Any],
        frames: int | Iterable[Any],
        interval: float = 50,
        *,
        fps: float | None = None,
        init_func: Callable[[], Any] | None = None,
        fargs: tuple[Any, ...] = (),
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
        self.frames: list[Any] = (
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
        fig: Any,
        frames_or_figs: Iterable[Any],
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
        self.artists: list[Any] = list(frames_or_figs)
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
    frames_or_callback: _BaseAnimation | Iterable[Any] | Callable[..., Any],
    path: str | os.PathLike[str],
    *,
    fps: float | None = None,
    dpi: float | None = None,
    backend: str | None = None,
    loops: int | None = None,
    fig: Any | None = None,
    frames: int | Iterable[Any] | None = None,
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
