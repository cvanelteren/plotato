"""Wave 3 behavioral tests for _animation_encode, _sphinx_ext_options, and _sphinx_ext_render."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import plotato as plt
from plotato._animation_encode import (
    _stream_rgba_to_ffmpeg,
    _write_gif_from_rgba_pillow,
)
from plotato._sphinx_ext_options import (
    PlotatoDirectiveError,
    _restore_plotato_state,
    _snapshot_plotato_state,
    _unwrap_figure,
    _validate_dpi,
    execute_plotato_snippet,
    parse_formats,
    resolve_script_path,
)
from plotato._sphinx_ext_render import (
    _format_error_message,
    _render_single_format,
    _sanitize_css_dimension,
    _uniquify_embed_html,
    format_sphinx_html_embed,
    render_plotato_block,
)


@pytest.fixture(autouse=True)
def _restore_current_figure():
    """Preserve plotato.figure._CURRENT_FIGURE identity across every test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_animation_encode_pillow_gif_and_mocked_ffmpeg_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_write_gif_from_rgba_pillow and _stream_rgba_to_ffmpeg handle odd dims, progress, errors, and BrokenPipe."""
    from PIL import Image as PilImage

    # Odd H and W (15x17) -> triggers pad filter for yuv420p; non-uniform RGB channels
    f0 = np.full((15, 17, 4), 120, dtype=np.uint8)
    f0[:7, :8, :3] = [20, 40, 220]
    f0[:, :, 3] = 255
    f1 = np.full((15, 17, 4), 200, dtype=np.uint8)
    f1[7:, 8:, :3] = [220, 60, 30]
    f1[:, :, 3] = 255

    # Pillow GIF with loop=0: decode and verify frame count, exact dimensions, and non-uniform pixels
    gif_out = tmp_path / "anim_pillow.gif"
    res_gif = _write_gif_from_rgba_pillow([f0, f1], gif_out, fps=10, loop=0)
    assert res_gif.is_file()
    with PilImage.open(res_gif) as im:
        assert im.format == "GIF"
        assert im.size == (17, 15)
        assert getattr(im, "n_frames", 1) == 2
        im.seek(0)
        im.load()
        arr0 = np.asarray(im.convert("RGB"), dtype=np.uint8)
        im.seek(1)
        im.load()
        arr1 = np.asarray(im.convert("RGB"), dtype=np.uint8)
        assert arr0.shape == (15, 17, 3) and int(np.ptp(arr0)) > 50
        assert arr1.shape == (15, 17, 3) and int(np.ptp(arr1)) > 50
        assert not np.array_equal(arr0, arr1)

    # 0 frames -> ValueError
    with pytest.raises(ValueError, match="0 frames"):
        _stream_rgba_to_ffmpeg(
            [],
            tmp_path / "empty.mp4",
            ffmpeg_bin="ffmpeg",
            eff_fps=10.0,
            eff_codec="libx264",
            bitrate_str=None,
            extra_list=[],
        )

    # Mocked ffmpeg Popen: success with odd dims, bitrate, extra_list, and progress_callback
    captured_cmds: list[list[str]] = []

    class _MockStdin:
        def __init__(self, *, broken: bool = False) -> None:
            self.written = 0
            self._broken = broken
            self.closed = False

        def write(self, data: bytes) -> int:
            if self._broken:
                raise BrokenPipeError("pipe closed")
            self.written += len(data)
            return len(data)

        def close(self) -> None:
            self.closed = True

    class _MockProc:
        def __init__(self, *, rc: int = 0, broken: bool = False) -> None:
            self.stdin = _MockStdin(broken=broken)
            self._rc = rc
            self.killed = False

        def wait(self) -> int:
            return self._rc

        def kill(self) -> None:
            self.killed = True

    monkeypatch.setattr(
        "plotato._animation_encode.subprocess.Popen",
        lambda cmd, **_kw: (captured_cmds.append(list(cmd)), _MockProc(rc=0))[1],
    )
    progress_calls: list[tuple[int, int]] = []
    mp4_out = tmp_path / "out.mp4"
    _stream_rgba_to_ffmpeg(
        [f0, f1],
        mp4_out,
        ffmpeg_bin="/usr/bin/ffmpeg",
        eff_fps=15.0,
        eff_codec="libx264",
        bitrate_str="1200k",
        extra_list=["-crf", "20"],
        total=2,
        progress_callback=lambda i, t: progress_calls.append((i, t)),
    )
    assert "-vf" in captured_cmds[-1]
    assert "-b:v" in captured_cmds[-1] and "1200k" in captured_cmds[-1]
    assert "-crf" in captured_cmds[-1]
    assert progress_calls == [(0, 2), (1, 2)]

    # Mismatched frame dimensions kills subprocess and raises ValueError
    bad_frame = np.zeros((10, 10, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="do not match"):
        _stream_rgba_to_ffmpeg(
            [f0, bad_frame],
            tmp_path / "mismatch.mp4",
            ffmpeg_bin="ffmpeg",
            eff_fps=10.0,
            eff_codec="libx264",
            bitrate_str=None,
            extra_list=[],
        )

    # BrokenPipeError or nonzero exit raises RuntimeError
    monkeypatch.setattr(
        "plotato._animation_encode.subprocess.Popen",
        lambda cmd, **_kw: _MockProc(rc=1, broken=True),
    )
    with pytest.raises(RuntimeError, match="ffmpeg exited with status 1"):
        _stream_rgba_to_ffmpeg(
            [f0, f1],
            tmp_path / "broken.mp4",
            ffmpeg_bin="ffmpeg",
            eff_fps=10.0,
            eff_codec="libx264",
            bitrate_str=None,
            extra_list=[],
        )


def test_sphinx_ext_options_and_render_full_paths(tmp_path: Path) -> None:
    """Sphinx options, state isolation, cache corruption recovery, error reporting, and HTML embed work."""
    # Option parsers and validation errors
    with pytest.raises(ValueError):
        parse_formats([123])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        _validate_dpi("not_a_number")
    with pytest.raises(ValueError, match="Invalid external"):
        resolve_script_path("bad\x00.py", source_dir=tmp_path)

    # Take snapshot BEFORE creating the figure so restore returns pre-test current figure
    snap = _snapshot_plotato_state()
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0], [1.0, 2.0])
    assert _unwrap_figure(fig) is fig
    assert _unwrap_figure(SimpleNamespace(fig=fig)) is fig
    assert _unwrap_figure("not-a-fig") is None

    # State snapshot/restore resets quarto state when snapshot lacked quarto_state
    snap["quarto_state"] = None
    _restore_plotato_state(snap)

    # execute_plotato_snippet: plt.close('all') clears created/shown figs; fallback captures `ax`
    figs_closed, ns1 = execute_plotato_snippet(
        "fig, ax = plt.subplots()\nax.plot([0, 1], [0, 1])\nfig.show()\nplt.close('all')\n"
    )
    assert figs_closed == [] and isinstance(ns1, dict)

    # Pre-populated namespace with `ax` only triggers fallback capture of `ax.figure`
    figs_ax, _ = execute_plotato_snippet("x = 1", namespace={"ax": ax})
    assert figs_ax == [fig]

    # _sanitize_css_dimension, _uniquify_embed_html with stray ids, format_sphinx_html_embed
    assert _sanitize_css_dimension("   ") is None
    assert _sanitize_css_dimension("420") == "420px"
    assert _sanitize_css_dimension("calc(100%)") is None

    raw_html = '<div data-plotato-uid="old1"><svg><clipPath id="clipA"></clipPath><g clip-path="url(#clipA)"></g></svg></div>'
    uniq = _uniquify_embed_html(raw_html)
    assert "old1" not in uniq and "clipA" in uniq and 'id="clipA"' not in uniq

    embed = format_sphinx_html_embed(
        [fig],
        include_runtime=True,
        alt="Plot",
        width="500px",
        align="right",
        classes=["custom"],
        caption="Figure 1",
    )
    assert (
        "margin-left: auto;" in embed and "<figcaption>Figure 1</figcaption>" in embed
    )
    with pytest.raises(TypeError):
        format_sphinx_html_embed([object()])

    with pytest.raises(ValueError, match="Unsupported static image format"):
        _render_single_format(fig, "bmp", 96.0, tmp_path / "x.bmp")

    msg, tb = _format_error_message(
        ValueError("boom"),
        source_file="doc.rst",
        source_line=None,
        script_path=tmp_path / "s.py",
    )
    assert "doc.rst" in msg and "script=" in msg and "ValueError" in tb

    # render_plotato_block: interactive + static formats, context store, cache hit, missing artifact & corrupt cache regeneration
    out_dir = tmp_path / "sphinx_out"
    code = "fig, ax = plt.subplots()\nax.plot([0, 1, 2], [0, 1, 4])\n"
    r1 = render_plotato_block(
        code,
        output_dir=out_dir,
        docname="guide",
        formats=("svg",),
        interactive=True,
        context=True,
    )
    assert r1.ok is True and r1.cached is False and r1.html_embed is not None

    # Delete generated svg -> forces cache invalidation and clean regeneration
    svg_path = r1.artifacts[0].files["svg"]
    svg_path.unlink()
    r2 = render_plotato_block(
        code,
        output_dir=out_dir,
        docname="guide",
        formats=("svg",),
        interactive=True,
    )
    assert r2.ok is True and r2.cached is False and svg_path.is_file()

    # Corrupt manifest JSON -> cleanly caught and regenerated
    manifest = out_dir / ".plotato_cache" / f"plotato_guide_{r2.cache_key}.json"
    manifest.write_text("{corrupt-json", encoding="utf-8")
    r3 = render_plotato_block(
        code,
        output_dir=out_dir,
        docname="guide",
        formats=("svg",),
        interactive=True,
    )
    assert r3.ok is True and r3.cached is False

    # Manifest with null raw_html in interactive mode triggers cache miss
    m_doc = json.loads(manifest.read_text(encoding="utf-8"))
    m_doc["artifacts"][0]["raw_html"] = None
    manifest.write_text(json.dumps(m_doc), encoding="utf-8")
    r4 = render_plotato_block(
        code,
        output_dir=out_dir,
        docname="guide",
        formats=("svg",),
        interactive=True,
    )
    assert r4.ok is True and r4.cached is False

    # Error path with fail_on_error=True raises PlotatoDirectiveError; fail_on_error=False captures error
    with pytest.raises(PlotatoDirectiveError):
        render_plotato_block(
            "raise RuntimeError('bad plot')", output_dir=out_dir, fail_on_error=True
        )
    r_err = render_plotato_block(
        "raise RuntimeError('bad plot')", output_dir=out_dir, fail_on_error=False
    )
    assert r_err.ok is False and "bad plot" in (r_err.error_message or "")
