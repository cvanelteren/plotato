"""GPU-accelerated animations (`FuncAnimation`, `ArtistAnimation`, `save_gif`) for Plotato."""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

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


def _coerce_rgba_frame(frame: Any, dpi: float, fast: bool) -> np.ndarray:
    """Normalize a Figure, PIL Image, or RGB(A) numpy array into contiguous `(H, W, 4)` uint8 RGBA."""
    if hasattr(frame, "to_rgba"):
        arr = np.asarray(frame.to_rgba(dpi=float(dpi), fast=bool(fast)), dtype=np.uint8)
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


def _write_gif_from_rgba(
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
    pil_frames[0].save(
        out,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=int(loop),
    )
    return out


class _BaseAnimation:
    """Shared rendering, GIF/HTML export, and ffmpeg video streaming driver."""

    fig: Any
    interval: float
    repeat: bool
    dpi: float

    def _on_render_start(self) -> None:
        return None

    def _frame_count(self) -> int:
        raise NotImplementedError

    def _render_frame_at(self, idx: int, dpi: float, fast: bool) -> np.ndarray:
        raise NotImplementedError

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

    def _iter_rgba_frames(
        self,
        dpi: float,
        fast: bool,
        progress_callback: Callable[[int, int], Any] | None = None,
    ) -> Iterator[np.ndarray]:
        total = self._frame_count()
        self._on_render_start()
        eff_dpi = float(dpi)
        eff_fast = bool(fast)
        for idx in range(total):
            rgba = self._render_frame_at(idx, eff_dpi, eff_fast)
            if progress_callback is not None:
                progress_callback(idx, total)
            yield rgba

    def _render_rgba_frames(
        self,
        dpi: float,
        fast: bool,
        progress_callback: Callable[[int, int], Any] | None = None,
    ) -> list[np.ndarray]:
        return list(
            self._iter_rgba_frames(
                dpi=dpi,
                fast=fast,
                progress_callback=progress_callback,
            )
        )

    def save_gif(
        self,
        path: str | os.PathLike[str],
        fps: float = 20,
        dpi: float = 150,
        fast: bool = True,
        *,
        loop: int = 0,
    ) -> Path:
        """Render all frames with `to_rgba(dpi=dpi, fast=fast)` and write an animated GIF."""
        rgba_frames = self._iter_rgba_frames(dpi=float(dpi), fast=bool(fast))
        return _write_gif_from_rgba(rgba_frames, path, fps=float(fps), loop=int(loop))

    def to_html(
        self,
        fps: float | None = None,
        dpi: float | None = None,
        fast: bool = True,
    ) -> str:
        """Render a self-contained HTML5 frame player with Play/Pause and scrubber slider."""
        eff_fps = self._resolve_fps(fps)
        eff_dpi = (
            float(dpi)
            if dpi is not None
            else float(getattr(self, "_default_html_dpi", 120.0))
        )
        rgba_frames = self._iter_rgba_frames(dpi=eff_dpi, fast=bool(fast))
        return self._html_from_rgba(rgba_frames, fps=eff_fps)

    def _repr_html_(self) -> str:
        return self.to_html()

    def save(
        self,
        filename: str | os.PathLike[str],
        *,
        writer: str | None = None,
        fps: float | None = None,
        dpi: float | None = None,
        codec: str | None = None,
        bitrate: int | str | None = None,
        extra_args: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        progress_callback: Callable[[int, int], Any] | None = None,
        fast: bool = True,
    ) -> Path:
        """Save animation to `.gif`, `.html`, or video (`.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`, `.apng`) via `ffmpeg`."""
        out = Path(filename)
        ext = out.suffix.lower()
        eff_fps = self._resolve_fps(fps)
        eff_dpi = float(dpi) if dpi is not None else float(self.dpi)
        writer_norm = writer.strip().lower() if isinstance(writer, str) else None
        if writer_norm is not None and writer_norm not in (
            "ffmpeg",
            "pillow",
            "gif",
            "html",
        ):
            raise ValueError(
                f"Unsupported writer {writer!r}; expected None, 'ffmpeg', 'pillow', 'gif', or 'html'"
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

        if ext == ".gif" and writer_norm != "ffmpeg":
            rgba_frames = self._iter_rgba_frames(
                dpi=eff_dpi, fast=bool(fast), progress_callback=progress_callback
            )
            loop = 0 if bool(getattr(self, "repeat", True)) else 1
            return _write_gif_from_rgba(rgba_frames, out, fps=eff_fps, loop=loop)

        if ext not in _VIDEO_EXTENSIONS and writer_norm != "ffmpeg":
            raise ValueError(
                f"Unsupported animation format {ext!r}; supported formats are "
                ".gif, .html, .mp4, .mkv, .webm, .mov, .avi, .apng"
            )

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError(
                "ffmpeg executable not found on PATH; install ffmpeg to export video animations"
            )

        eff_codec = (
            str(codec)
            if codec is not None
            else (_DEFAULT_VIDEO_CODECS.get(ext, "gif" if ext == ".gif" else "libx264"))
        )

        self._on_render_start()
        frame0 = self._render_frame_at(0, eff_dpi, bool(fast))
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

        if bitrate is not None:
            if isinstance(bitrate, (int, float, np.integer, np.floating)):
                cmd.extend(["-b:v", f"{int(bitrate)}k"])
            else:
                cmd.extend(["-b:v", str(bitrate)])

        if metadata is not None:
            for mk, mv in metadata.items():
                cmd.extend(["-metadata", f"{mk}={mv}"])

        if extra_args is not None:
            cmd.extend(str(arg) for arg in extra_args)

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
                if progress_callback is not None:
                    progress_callback(0, total)
                for idx in range(1, total):
                    frame_i = self._render_frame_at(idx, eff_dpi, bool(fast))
                    if frame_i.shape[:2] != (h, w):
                        raise ValueError(
                            f"Frame {idx} dimensions {frame_i.shape[:2]} do not match frame 0 {(h, w)}"
                        )
                    proc.stdin.write(frame_i.tobytes())
                    if progress_callback is not None:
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
                stderr_text = (
                    stderr_file.read().decode("utf-8", errors="replace").strip()
                )
                raise RuntimeError(
                    f"ffmpeg exited with status {rc}"
                    + (f": {stderr_text}" if stderr_text else "")
                )
        return out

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


class FuncAnimation(_BaseAnimation):
    """Frame-based animation driver rendering at GPU speed via `fig.to_rgba(...)`."""

    def __init__(
        self,
        fig: Any,
        func: Callable[..., Any],
        frames: int | Iterable[Any],
        interval: float = 50,
        *,
        init_func: Callable[[], Any] | None = None,
        fargs: tuple[Any, ...] = (),
        repeat: bool = True,
        dpi: float = 150,
    ) -> None:
        self.fig = fig
        self.func = func
        self.frames: list[Any] = (
            list(range(int(frames)))
            if isinstance(frames, (int, np.integer))
            else list(frames)
        )
        self.interval = float(interval)
        self.init_func = init_func
        self.fargs = tuple(fargs)
        self.repeat = bool(repeat)
        self.dpi = float(dpi)
        self._default_html_dpi = 120.0

    def _on_render_start(self) -> None:
        if self.init_func is not None:
            self.init_func()

    def _frame_count(self) -> int:
        return len(self.frames)

    def _render_frame_at(self, idx: int, dpi: float, fast: bool) -> np.ndarray:
        res = self.func(self.frames[idx], *self.fargs)
        target = res if (res is not None and hasattr(res, "to_rgba")) else self.fig
        if target is None:
            raise ValueError(
                "FuncAnimation requires a Figure or an update function returning a Figure"
            )
        return _coerce_rgba_frame(target, dpi=float(dpi), fast=bool(fast))


class ArtistAnimation(_BaseAnimation):
    """Animation driver built from a pre-populated sequence of Figures, RGBA arrays, or callables."""

    def __init__(
        self,
        fig: Any,
        frames_or_figs: Iterable[Any],
        *,
        interval: float = 50,
        repeat: bool = True,
        dpi: float = 120,
    ) -> None:
        self.fig = fig
        self.artists: list[Any] = list(frames_or_figs)
        self.frames = self.artists
        self.interval = float(interval)
        self.repeat = bool(repeat)
        self.dpi = float(dpi)
        self._default_html_dpi = float(dpi)

    def _frame_count(self) -> int:
        return len(self.artists)

    def _render_frame_at(self, idx: int, dpi: float, fast: bool) -> np.ndarray:
        item = self.artists[idx]
        if callable(item) and not hasattr(item, "to_rgba"):
            res = item()
            target = res if res is not None else self.fig
            if target is None:
                raise ValueError(
                    "ArtistAnimation callable frame returned None without a fallback Figure"
                )
            return _coerce_rgba_frame(target, dpi=float(dpi), fast=bool(fast))
        return _coerce_rgba_frame(item, dpi=float(dpi), fast=bool(fast))


def save_gif(
    source: _BaseAnimation | Iterable[Any],
    path: str | os.PathLike[str],
    fps: float = 20,
    dpi: float = 150,
    fast: bool = True,
    *,
    loop: int = 0,
) -> Path:
    """Save a `FuncAnimation`, `ArtistAnimation`, sequence of `Figure`s, or RGBA frames as an animated GIF."""
    if isinstance(source, _BaseAnimation):
        return source.save_gif(path, fps=fps, dpi=dpi, fast=fast, loop=loop)

    rgba_frames = (
        _coerce_rgba_frame(item, dpi=float(dpi), fast=bool(fast)) for item in source
    )
    return _write_gif_from_rgba(rgba_frames, path, fps=float(fps), loop=int(loop))


__all__ = [
    "FuncAnimation",
    "ArtistAnimation",
    "save_gif",
]
