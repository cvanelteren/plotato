"""Wave 3 behavioral tests for viewer.py, streaming.py, and quarto.py (headless/mocked)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import plotato as plt
from plotato import quarto as quarto_mod
from plotato import viewer as viewer_mod


class _FakePipe:
    def __init__(
        self,
        lines: list[bytes] | None = None,
        *,
        fail_write: bool = False,
        fail_close: bool = False,
    ) -> None:
        self._lines = list(lines or [])
        self.written: list[bytes] = []
        self.closed = False
        self._fail_write = fail_write
        self._fail_close = fail_close

    def write(self, data: bytes) -> int:
        if self._fail_write:
            raise OSError("broken pipe")
        self.written.append(data)
        return len(data)

    def flush(self) -> None:
        if self._fail_write:
            raise OSError("broken flush")

    def readline(self) -> bytes:
        if self._lines:
            item = self._lines.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return b""

    def close(self) -> None:
        self.closed = True
        if self._fail_close:
            raise OSError("close failed")


class _FakeProc:
    def __init__(
        self,
        *,
        alive: bool = True,
        stdin: object = None,
        stdout: object = None,
        timeout_on_wait: bool = False,
    ) -> None:
        self._alive = alive
        self.stdin = stdin
        self.stdout = stdout
        self.terminated = False
        self.killed = False
        self._timeout_on_wait = timeout_on_wait

    def poll(self):
        return None if self._alive else 0

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        if self._timeout_on_wait:
            raise subprocess.TimeoutExpired("fake", timeout or 1.0)
        self._alive = False
        return 0

    def kill(self) -> None:
        self.killed = True
        self._alive = False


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


def test_viewer_live_session_ipc_callbacks_launch_and_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LiveViewerSession, _find_native_viewer_binary, launch_detached_window, and main() work headlessly."""
    # _find_native_viewer_binary returns None or executable path cleanly
    found = viewer_mod._find_native_viewer_binary()
    assert found is None or isinstance(found, str)

    # _invoke_control_callback fallback when inspect.signature fails
    called_vals: list[object] = []

    class _NoSigCallable:
        __signature__ = None

        def __call__(self, val: object) -> None:
            called_vals.append(val)

    monkeypatch.setattr(
        viewer_mod.inspect,
        "signature",
        lambda _fn: (_ for _ in ()).throw(ValueError("no sig")),
    )
    viewer_mod._invoke_control_callback(
        _NoSigCallable(), 3.5, {"type": "control_change"}
    )
    assert called_vals == [3.5]

    # LiveViewerSession with failing stdin, missing stdin, dead proc, and failing callbacks
    spec_file = tmp_path / "live_spec.json"
    spec_file.write_text("{}", encoding="utf-8")

    # 1. Missing stdin -> send_command False; dead proc -> update False
    sess_no_stdin = viewer_mod.LiveViewerSession(
        _FakeProc(alive=True, stdin=None), spec_file, ipc=True
    )
    assert sess_no_stdin.send_command({"type": "ping"}) is False
    sess_dead = viewer_mod.LiveViewerSession(
        _FakeProc(alive=False), spec_file, ipc=True
    )
    assert sess_dead.update("{}") is False

    # 2. Failing stdin write -> send_command returns False; invalid JSON falls back to file replace
    bad_stdin = _FakePipe(fail_write=True, fail_close=True)
    stdout_events = _FakePipe(
        [
            b"\n",
            b"not-json\n",
            b'{"type": "control_change", "id": "gain", "value": 2.0}\n',
            b'{"type": "selection", "brush_id": "brush_0", "indices": [1, 2]}\n',
        ]
    )
    proc_timeout = _FakeProc(
        alive=True, stdin=bad_stdin, stdout=stdout_events, timeout_on_wait=True
    )
    sess = viewer_mod.LiveViewerSession(
        proc_timeout,
        spec_file,
        ipc=True,
        control_callbacks={
            "gain": [lambda _v: (_ for _ in ()).throw(RuntimeError("ctrl err"))]
        },
        selection_callbacks={
            "brush_0": [lambda _ev: (_ for _ in ()).throw(RuntimeError("sel err"))]
        },
        on_event=lambda _ev: (_ for _ in ()).throw(RuntimeError("ev err")),
    )
    if sess._reader_thread is not None:
        sess._reader_thread.join(timeout=2.0)

    assert sess.send_command({"type": "patch", "ops": []}) is False
    assert sess.update("not-valid-json") is True
    assert spec_file.read_text(encoding="utf-8") == "not-valid-json"

    # Unwritable spec_path directory -> update returns False
    sess_bad_path = viewer_mod.LiveViewerSession(
        _FakeProc(alive=True), tmp_path / "missing_dir" / "s.json", ipc=False
    )
    assert sess_bad_path.update('{"ok": true}') is False

    # close() handles close OSError, wait TimeoutExpired -> kill(), and cleans up spec_file
    sess.close()
    assert proc_timeout.killed is True
    assert not spec_file.exists()

    # launch_detached_window with mocked Popen and native binary / fallback python -m
    launched_cmds: list[list[str]] = []

    def _fake_popen(cmd, **_kw):
        launched_cmds.append(list(cmd))
        return _FakeProc(alive=False)

    monkeypatch.setattr(viewer_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(
        viewer_mod, "_find_native_viewer_binary", lambda: "/usr/bin/fake-view"
    )
    p1 = viewer_mod.launch_detached_window('{"a": 1}', title="Detached")
    assert (
        p1 is not None
        and launched_cmds[-1][0] == "/usr/bin/fake-view"
        and "--title" in launched_cmds[-1]
    )
    Path(launched_cmds[-1][1]).unlink(missing_ok=True)

    monkeypatch.setattr(viewer_mod, "_find_native_viewer_binary", lambda: None)
    p2 = viewer_mod.launch_detached_window('{"a": 2}')
    assert p2 is not None and "-m" in launched_cmds[-1]
    Path(launched_cmds[-1][3]).unlink(missing_ok=True)

    # viewer.main() with mocked FigureHandle.from_json + --delete + --cleanup-on-exit
    main_spec = tmp_path / "main_fig.json"
    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])
    main_spec.write_text(fig.to_json(), encoding="utf-8")

    shown_titles: list[str | None] = []
    import plotato._plotato as native_mod

    monkeypatch.setattr(
        native_mod.FigureHandle,
        "from_json",
        staticmethod(
            lambda _s: SimpleNamespace(
                show=lambda title=None: shown_titles.append(title)
            )
        ),
    )
    viewer_mod.main(
        [str(main_spec), "--title", "CLI Test", "--delete", "--cleanup-on-exit"]
    )
    assert shown_titles == ["CLI Test"]
    assert not main_spec.exists()


def test_streaming_queued_guide_flush_and_loop_budget() -> None:
    """StreamPlot flushes queued guides on render_rgba/render_png/render_svg and handles stream_loop."""
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    sf = ax.stream_plot(capacity=64, labels=["Live"])
    sf.append(0.0, 0.5)
    sf.append(1.0, 1.2)

    import io

    from PIL import Image as PilImage

    # Queue a legend before each render call so queued-guide flush branches trigger
    fig.legend(loc="r", queue=True)
    rgba = sf.render_rgba(dpi=72.0)
    assert (
        rgba.ndim == 3
        and rgba.shape[0] > 50
        and rgba.shape[1] > 50
        and rgba.shape[2] == 4
        and rgba.dtype == np.uint8
        and int(np.ptp(rgba[:, :, :3])) > 50
    )

    fig.legend(loc="b", queue=True)
    png = sf.render_png(dpi=72.0)
    with PilImage.open(io.BytesIO(png)) as im:
        im.load()
        assert im.size[0] > 50 and im.size[1] > 50
        arr_png = np.asarray(im.convert("RGB"), dtype=np.uint8)
        assert int(np.ptp(arr_png)) > 50

    fig.legend(loc="t", queue=True)
    svg = sf.render_svg()
    assert svg.startswith("<svg") and "Live" in svg and "<path" in svg

    # run_loop with max_frames and fast frame budget (exercises sleep/max_frames exit)
    stats = sf.run_loop(
        [(2.0, 1.5), (3.0, 2.0), (4.0, 2.5)],
        max_frames=2,
        fps=500.0,
    )
    assert stats.frames >= 2


def test_quarto_helpers_mime_filtering_and_display_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """quarto format validation, MIME filters, CSS dims, and QuartoEmbed _repr_mimebundle_ work."""
    with pytest.raises(TypeError):
        quarto_mod._normalize_quarto_format(123, "fmt")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        quarto_mod._validate_positive_float_arg("dpi", True)
    with pytest.raises(ValueError):
        quarto_mod._validate_positive_float_arg("dpi", "bad")
    with pytest.raises(ValueError):
        quarto_mod._validate_positive_float_arg("dpi", -10.0)

    saved_q = dict(quarto_mod._QUARTO_STATE)
    try:
        quarto_mod._QUARTO_STATE["enabled"] = True
        quarto_mod._QUARTO_STATE["format"] = "png"
        assert (
            quarto_mod._quarto_allows_mime("image/png", is_3d_or_html_backend=False)
            is True
        )
        quarto_mod._QUARTO_STATE["format"] = "svg"
        assert (
            quarto_mod._quarto_allows_mime("image/svg+xml", is_3d_or_html_backend=False)
            is True
        )
        quarto_mod._QUARTO_STATE["format"] = "pdf"
        assert (
            quarto_mod._quarto_allows_mime(
                "application/pdf", is_3d_or_html_backend=False
            )
            is True
        )
        quarto_mod._QUARTO_STATE["format"] = "auto"
        assert (
            quarto_mod._quarto_allows_mime("text/html", is_3d_or_html_backend=True)
            is True
        )
        assert (
            quarto_mod._quarto_allows_mime("text/html", is_3d_or_html_backend=False)
            is False
        )
        assert (
            quarto_mod._quarto_allows_mime(
                "application/pdf", is_3d_or_html_backend=False
            )
            is False
        )
    finally:
        quarto_mod._QUARTO_STATE.clear()
        quarto_mod._QUARTO_STATE.update(saved_q)

    assert quarto_mod._format_css_dim("width", "   ") is None
    with pytest.raises(ValueError):
        quarto_mod._format_css_dim("width", -5.0)

    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5])
    monkeypatch.setenv("QUARTO_FIG_DPI", "120")

    import io

    from PIL import Image as PilImage

    saved_q2 = dict(quarto_mod._QUARTO_STATE)
    try:
        quarto_mod._QUARTO_STATE["enabled"] = True
        expected_primary_mime = {
            "png": "image/png",
            "svg": "image/svg+xml",
            "html": "text/html",
            "pdf": "application/pdf",
        }
        for fmt in ("png", "svg", "html", "pdf"):
            quarto_mod._QUARTO_STATE["format"] = fmt
            disp = quarto_mod.QuartoEmbed(fig)
            assert disp._effective_dpi() == 120.0
            bundle = disp._repr_mimebundle_(
                include={"text/html", "image/svg+xml", "image/png", "application/pdf"},
                exclude={"text/plain"},
            )
            data_map = bundle[0] if isinstance(bundle, tuple) else bundle
            assert isinstance(data_map, dict)
            prim_key = expected_primary_mime[fmt]
            assert prim_key in data_map
            payload = data_map[prim_key]
            if fmt == "png":
                assert isinstance(payload, bytes)
                with PilImage.open(io.BytesIO(payload)) as im:
                    im.load()
                    assert im.size[0] > 100 and im.size[1] > 100
                    assert (
                        int(np.ptp(np.asarray(im.convert("RGB"), dtype=np.uint8))) > 50
                    )
            elif fmt == "svg":
                assert (
                    isinstance(payload, str)
                    and "<svg" in payload
                    and "<path" in payload
                )
            elif fmt == "html":
                assert (
                    isinstance(payload, str)
                    and "<svg" in payload
                    and "<path" in payload
                )
            elif fmt == "pdf":
                assert (
                    isinstance(payload, bytes)
                    and payload.startswith(b"%PDF")
                    and len(payload) > 200
                )

        quarto_mod._QUARTO_STATE["format"] = "png"
        disp_png = quarto_mod.QuartoEmbed(fig)
        assert disp_png._repr_html_() is None
    finally:
        quarto_mod._QUARTO_STATE.clear()
        quarto_mod._QUARTO_STATE.update(saved_q2)
