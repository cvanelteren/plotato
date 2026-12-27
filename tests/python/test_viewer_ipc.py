"""Headless tests for bidirectional `--stdio-ipc` protocol and callback dispatch in `plotato.viewer`."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from plotato import viewer as viewer_mod


class _PipeMockPopen:
    """In-memory bidirectional pipe mock of `subprocess.Popen` for headless IPC tests."""

    def __init__(
        self,
        cmd: list[str],
        stdout_lines: list[str] | None = None,
        **_kwargs: Any,
    ) -> None:
        self.cmd = list(cmd)
        self.returncode: int | None = None
        self.stdin = io.BytesIO()
        payload = "".join(f"{line}\n" for line in (stdout_lines or ())).encode("utf-8")
        self.stdout = io.BytesIO(payload)
        self.terminated = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if self.returncode is None:
            self.returncode = 0

    def kill(self) -> None:
        if self.returncode is None:
            self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def written_commands(self) -> list[dict[str, Any]]:
        raw = self.stdin.getvalue().decode("utf-8")
        return [json.loads(line) for line in raw.splitlines() if line.strip()]


def test_live_viewer_session_dispatches_control_selection_and_generic_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events_in = [
        '{"type":"ready","version":1}',
        "{malformed-json-line}",
        '{"type":"control_change","id":"freq","value":2.5,"final":false}',
        '{"type":"control_change","id":"freq","value":3.0,"final":true}',
        (
            '{"type":"selection","brush_id":"main","axes_id":0,"mode":"lasso",'
            '"indices":[1,4],"points":[{"axes_id":0,"series_index":0,"point_index":1,'
            '"x":1.0,"y":2.0,"series_label":"Signal"}],"bounds":{"xmin":0.5,"xmax":4.5,'
            '"ymin":1.0,"ymax":5.0}}'
        ),
        '{"type":"exported","format":"tiff300","path":"pub.tiff","bytes":4096}',
    ]
    spawned: list[_PipeMockPopen] = []

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _PipeMockPopen:
        assert "--stdio-ipc" in cmd
        assert kwargs.get("stdin") is subprocess.PIPE
        assert kwargs.get("stdout") is subprocess.PIPE
        proc = _PipeMockPopen(cmd, stdout_lines=events_in)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(
        viewer_mod, "_find_native_viewer_binary", lambda: "/usr/local/bin/plotato-view"
    )
    monkeypatch.setattr(subprocess, "Popen", _fake_popen)

    seen_values: list[float] = []
    seen_pairs: list[tuple[float, bool]] = []
    seen_selections: list[dict[str, Any]] = []
    seen_all: list[str] = []
    done = threading.Event()

    def _on_event(ev: dict[str, Any]) -> None:
        seen_all.append(str(ev.get("type")))
        if ev.get("type") == "exported":
            done.set()

    session = viewer_mod.launch_live_window(
        '{"axes": []}',
        title="IPC Test",
        ipc=True,
        control_callbacks={
            "freq": [
                lambda v: seen_values.append(float(v)),
                lambda v, ev: seen_pairs.append((float(v), bool(ev.get("final")))),
            ]
        },
        selection_callbacks={"main": [lambda sel: seen_selections.append(sel)]},
        on_event=_on_event,
    )
    try:
        assert done.wait(timeout=2.0), (
            "IPC reader thread should dispatch all valid events"
        )
        assert seen_values == [2.5, 3.0]
        assert seen_pairs == [(2.5, False), (3.0, True)]
        assert len(seen_selections) == 1
        assert seen_selections[0]["indices"] == [1, 4]
        assert seen_selections[0]["mode"] == "lasso"
        assert seen_all == [
            "ready",
            "control_change",
            "control_change",
            "selection",
            "exported",
        ]

        # Push outgoing commands over stdin JSONL
        assert session.send_patch(
            [{"op": "replace", "path": "/axes/0/config/title", "value": "Updated"}],
            layout_invariant=True,
        )
        assert session.send_stream_delta(
            {
                "protocol_version": 1,
                "generation": 2,
                "layout_dirty": False,
                "streams": [],
            }
        )
        assert session.set_control("freq", 4.25)
        assert session.update('{"axes": [], "suptitle": "Live"}')

        cmds = spawned[0].written_commands()
        assert [c["type"] for c in cmds] == [
            "patch",
            "stream_delta",
            "set_control",
            "replace_spec",
        ]
        assert cmds[0]["layout_invariant"] is True
        assert cmds[2] == {"type": "set_control", "id": "freq", "value": 4.25}
        assert cmds[3]["spec"]["suptitle"] == "Live"
    finally:
        session.close()


def test_real_subprocess_bidirectional_stdio_ipc_round_trip(tmp_path: Path) -> None:
    """Spawn a real Python child process echoing JSONL IPC commands back as events."""
    helper_script = tmp_path / "fake_ipc_viewer.py"
    helper_script.write_text(
        """\
import json, sys
print(json.dumps({"type": "ready", "version": 1}), flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    cmd = json.loads(line)
    if cmd.get("type") == "set_control":
        print(
            json.dumps({"type": "control_change", "id": cmd["id"], "value": cmd["value"], "final": True}),
            flush=True,
        )
    elif cmd.get("type") == "close":
        break
""",
        encoding="utf-8",
    )
    spec_path = tmp_path / "spec.json"
    spec_path.write_text("{}", encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, str(helper_script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )

    ready_ev = threading.Event()
    change_ev = threading.Event()
    received: list[tuple[str, Any]] = []

    session = viewer_mod.LiveViewerSession(
        proc=proc,
        spec_path=spec_path,
        ipc=True,
        on_event=lambda ev: ready_ev.set() if ev.get("type") == "ready" else None,
    )
    session.on_control_change(
        "gain",
        lambda val: (received.append(("gain", val)), change_ev.set()),
    )

    try:
        assert ready_ev.wait(timeout=3.0)
        assert session.set_control("gain", 7.5)
        assert change_ev.wait(timeout=3.0)
        assert received == [("gain", 7.5)]
    finally:
        session.close()
        deadline = time.monotonic() + 2.0
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert proc.poll() is not None


def test_watch_only_mode_remains_backwards_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default `launch_live_window(..., ipc=False)` omits `--stdio-ipc` and uses atomic file writes."""
    spawned: list[_PipeMockPopen] = []

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _PipeMockPopen:
        assert "--stdio-ipc" not in cmd
        assert "stdin" not in kwargs
        assert "stdout" not in kwargs
        proc = _PipeMockPopen(cmd)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(
        viewer_mod, "_find_native_viewer_binary", lambda: "/usr/local/bin/plotato-view"
    )
    monkeypatch.setattr(subprocess, "Popen", _fake_popen)

    session = viewer_mod.launch_live_window('{"axes": []}', title="Watch Only")
    try:
        assert session.ipc_enabled is False
        assert session.send_patch([{"op": "add", "path": "/a", "value": 1}]) is False
        assert session.update('{"axes": [], "suptitle": "FromFile"}') is True
        assert (
            json.loads(session.spec_path.read_text(encoding="utf-8"))["suptitle"]
            == "FromFile"
        )
    finally:
        session.close()


def test_viewer_cli_accepts_stdio_ipc_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec_file = tmp_path / "ipc_cli.json"
    spec_file.write_text('{"axes": []}', encoding="utf-8")
    shown: list[str | None] = []

    class _FakeHandle:
        @classmethod
        def from_json(cls, _spec: str) -> _FakeHandle:
            return cls()

        def show(self, title: str | None = None) -> None:
            shown.append(title)

    import plotato._plotato as plotato_ext

    monkeypatch.setattr(plotato_ext, "FigureHandle", _FakeHandle)
    viewer_mod.main([str(spec_file), "--watch", "--stdio-ipc", "--title", "IPC CLI"])
    assert shown == ["IPC CLI"]
