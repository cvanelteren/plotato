"""Native Rust & GPU-accelerated animations (`Animation`, `FuncAnimation`, `ArtistAnimation`, `save_animation`, `save_gif`) for Plotato."""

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
            stderr_text = (
                stderr_file.read().decode("utf-8", errors="replace").strip()
            )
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
        """Render all frames and encode lossless APNG bytes natively in Rust."""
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
        """Render all frames and encode GIF89a bytes natively in Rust."""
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
        """Render all frames and write an animated GIF89a file via Plotato's native Rust encoder."""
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
        """Save animation to `.apng`, `.gif`, `.html`, or video (`.mp4`, `.webm`, `.mkv`, `.mov`, `.avi`) via native Rust / `ffmpeg`."""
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
    """High-level native Rust animation container built from a sequence of `Figure`s or RGBA frames.

    `loops` specifies total plays (`0` = infinite, `1` = play once, `k >= 2` = play `k` times).
    When `loops` is `None`, `repeat=True` defaults to `0` (infinite) and `repeat=False` defaults to `1` (play once).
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
    """Frame-based animation driver rendering natively in Rust (parallel CPU `cpu_direct` or `wgpu`)."""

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
    """Animation driver built from a pre-populated sequence of Figures, RGBA arrays, or callables."""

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
    """Save a sequence of `Figure`s, an `Animation`/`FuncAnimation`, or a frame callback to `.apng`, `.gif`, `.mp4`, or `.webm`.

    When `frames_or_callback` is already an `Animation`/`FuncAnimation`/`ArtistAnimation`,
    omitted (`None`) keyword arguments preserve the animation's configured `fps`, `dpi`,
    `backend`, `loops`, and `repeat` settings.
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
    """Save a `FuncAnimation`, `ArtistAnimation`, sequence of `Figure`s, or RGBA frames as an animated GIF."""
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
        eff_backend = backend if backend is not None else ("cpu" if fast else "wgpu-quality")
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
    "FuncAnimation",
    "ArtistAnimation",
    "save_animation",
    "save_gif",
]
