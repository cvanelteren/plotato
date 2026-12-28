"""Video/file export and RGBA HTML encoding methods for animations."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ._animation_base import _BaseAnimationCoreMixin
from ._animation_embed import _BaseAnimationEmbedMixin
from ._animation_encode import (
    _rgba_to_png_b64,
    _stream_rgba_to_ffmpeg,
    _write_gif_from_rgba_pillow,
)
from ._animation_runtime import _DEFAULT_VIDEO_CODECS, _VIDEO_EXTENSIONS
from ._plotato import encode_rgba_apng as _rust_encode_rgba_apng
from ._plotato import encode_rgba_gif as _rust_encode_rgba_gif
from ._plotato import save_animation_native as _rust_save_animation_native


if TYPE_CHECKING:
    from ._typing_hosts import _BaseAnimationMixinHost as _MixinBase
else:
    _MixinBase = object


class _BaseAnimationSaveMixin(_MixinBase):
    """Mixin providing methods for ``_BaseAnimation``."""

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
        metadata: Mapping[str, object] | None = None,
        progress_callback: Callable[[int, int], object] | None = None,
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


class _BaseAnimation(
    _BaseAnimationCoreMixin, _BaseAnimationEmbedMixin, _BaseAnimationSaveMixin
):
    """Shared rendering, native Rust APNG/GIF/HTML export, and zero-copy ffmpeg streaming driver.

    Playback count semantics (`loops`):
    - `0`: infinite loop (APNG `acTL.num_plays = 0`, GIF `NETSCAPE2.0` infinite)
    - `1` (or `repeat=False` when `loops is None`): play once / no repeat (APNG `num_plays = 1`, GIF no loop extension)
    - `k >= 2`: play `k` total times (APNG `num_plays = k`, GIF `NETSCAPE2.0` repeat count `k - 1`)
    """
