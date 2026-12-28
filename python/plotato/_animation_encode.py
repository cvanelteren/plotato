"""Native figure frame rendering, GIF encoding, and ffmpeg streaming helpers."""

from __future__ import annotations

import logging

import base64
import io
import os
import subprocess
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost
    from .figure import Figure

import numpy as np
from PIL import Image

from ._animation_runtime import _YUV420P_CODECS
from ._bridge import figure_bridge, has_figure_handle
from ._plotato import encode_rgba_gif as _rust_encode_rgba_gif

_LOGGER = logging.getLogger("plotato")


def _is_native_figure(obj: Any) -> bool:
    return (
        has_figure_handle(obj)
        and hasattr(obj, "_flush_guide_queue")
        and figure_bridge(obj).has_method("clone_handle")
        and not getattr(obj, "_external_slots", None)
    )


def _snapshot_native_handle(fig: Figure | _FigureMixinHost) -> Any:
    fig._flush_guide_queue()
    return figure_bridge(fig).clone_handle()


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
            except OSError as _exc:
                _LOGGER.debug(
                    "_animation_encode._stream_rgba_to_ffmpeg: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
            proc.kill()
            proc.wait()
            raise
        finally:
            try:
                proc.stdin.close()
            except OSError as _exc:
                _LOGGER.debug(
                    "_animation_encode._stream_rgba_to_ffmpeg: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )

        rc = proc.wait()
        if pipe_error is not None or rc != 0:
            stderr_file.seek(0)
            stderr_text = stderr_file.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"ffmpeg exited with status {rc}"
                + (f": {stderr_text}" if stderr_text else "")
            )
    return out
