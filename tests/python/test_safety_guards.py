"""Regression tests for PyO3 recursion caps, GIL-free exports, and animation ffmpeg pipes."""

from __future__ import annotations

import concurrent.futures
import json
import shutil
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

from plotato.animation import ArtistAnimation

try:
    from plotato._plotato import FigureHandle
except ImportError:  # pragma: no cover
    FigureHandle = None


@pytest.mark.skipif(
    FigureHandle is None, reason="compiled _plotato extension unavailable"
)
def test_cyclic_color_norm_raises_value_error() -> None:
    handle = FigureHandle(1, 1)
    cyclic_norm: dict[str, object] = {
        "kind": "discrete",
        "boundaries": [0.0, 1.0, 2.0],
    }
    cyclic_norm["inner"] = cyclic_norm

    with pytest.raises(ValueError, match="maximum depth"):
        handle.add_hexbin(0, [0.0, 1.0], [0.0, 1.0], norm=cyclic_norm)


@pytest.mark.skipif(
    FigureHandle is None, reason="compiled _plotato extension unavailable"
)
def test_cyclic_legend_entry_raises_value_error() -> None:
    handle = FigureHandle(1, 1)
    cyclic_entry: dict[str, object] = {
        "label": "Recursive",
        "kind": "tuple",
    }
    cyclic_entry["swatches"] = [cyclic_entry]

    with pytest.raises(ValueError, match="maximum depth"):
        handle.add_legend("axes", axes_id=0, loc="ur", entries=[cyclic_entry])


@pytest.mark.skipif(
    FigureHandle is None, reason="compiled _plotato extension unavailable"
)
def test_figure_handle_concurrent_exports() -> None:
    handle = FigureHandle(1, 1)
    xs = np.linspace(0.0, 2.0 * np.pi, 128)
    handle.add_line(0, xs, np.sin(xs), label="sin")
    handle.add_line(0, xs, np.cos(xs), label="cos")
    handle.format_axes(0, title="Concurrency Test", xlabel="x", ylabel="y")

    def export_worker(idx: int) -> tuple[int, int, int, int, int]:
        svg = handle.to_svg()
        pdf = handle.to_pdf()
        html = handle.to_html()
        layout = handle.layout_json()
        spec_json = handle.to_json()
        roundtrip = FigureHandle.from_json(spec_json)
        assert "<svg" in svg and "</svg>" in svg
        assert pdf.startswith(b"%PDF-")
        assert "<svg" in html
        assert "figure_width_pt" in json.loads(layout)
        assert "<svg" in roundtrip.to_svg()
        return (idx, len(svg), len(pdf), len(html), len(spec_json))

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(export_worker, range(12)))

    assert len(results) == 12
    # All workers should produce deterministic export sizes for the same FigureHandle.
    svg_sizes = {r[1] for r in results}
    assert len(svg_sizes) == 1


def _write_fake_ffmpeg(script_path: Path, *, exit_code: int, stderr_bytes: int) -> Path:
    script_path.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        f"sys.stderr.buffer.write(b'E' * {stderr_bytes})\n"
        "sys.stderr.buffer.write(b'\\nFAKE_FFMPEG_DONE\\n')\n"
        "sys.stderr.buffer.flush()\n"
        "data = sys.stdin.buffer.read()\n"
        f"if {exit_code} == 0:\n"
        "    pathlib.Path(sys.argv[-1]).write_bytes(b'OK:' + str(len(data)).encode())\n"
        f"sys.exit({exit_code})\n",
        encoding="utf-8",
    )
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR)
    return script_path


def test_animation_ffmpeg_large_stderr_does_not_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writing >256 KB to stderr before reading stdin must not deadlock ffmpeg piping."""
    fake_ffmpeg = _write_fake_ffmpeg(
        tmp_path / "fake_ffmpeg_ok.py", exit_code=0, stderr_bytes=256 * 1024
    )
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(fake_ffmpeg) if name == "ffmpeg" else None,
    )

    # 8 frames of 64x64 RGBA (~128 KB stdin) exceeds pipe buffer alongside 256 KB stderr.
    frames = [np.full((64, 64, 4), i * 20, dtype=np.uint8) for i in range(8)]
    anim = ArtistAnimation(None, frames, interval=50)
    out_path = tmp_path / "out.mp4"

    result = anim.save(out_path, writer="ffmpeg")
    assert result == out_path
    assert out_path.exists()
    expected_bytes = sum(frame.nbytes for frame in frames)
    assert out_path.read_bytes() == f"OK:{expected_bytes}".encode()


def test_animation_ffmpeg_large_stderr_reported_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_ffmpeg = _write_fake_ffmpeg(
        tmp_path / "fake_ffmpeg_fail.py", exit_code=2, stderr_bytes=128 * 1024
    )
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: str(fake_ffmpeg) if name == "ffmpeg" else None,
    )

    frames = [np.zeros((32, 32, 4), dtype=np.uint8) for _ in range(4)]
    anim = ArtistAnimation(None, frames, interval=50)

    with pytest.raises(RuntimeError, match="FAKE_FFMPEG_DONE"):
        anim.save(tmp_path / "fail.mp4", writer="ffmpeg")
