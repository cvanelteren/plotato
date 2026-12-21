"""Tests for non-blocking interactive `fig.show()` and live-updating viewer sessions."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import plotato as plt
from plotato import viewer as viewer_mod

figure_mod = importlib.import_module("plotato.figure")


class _FakePopen:
    """Minimal mock of `subprocess.Popen` for testing live viewer sessions without GUI."""

    def __init__(
        self,
        cmd: list[str],
        *,
        start_new_session: bool = False,
        close_fds: bool = True,
    ) -> None:
        self.cmd = list(cmd)
        self.start_new_session = start_new_session
        self.close_fds = close_fds
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False
        self.wait_calls = 0

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if self.returncode is None:
            self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        if self.returncode is None:
            self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def _patch_non_zmq_popen(
    monkeypatch: pytest.MonkeyPatch,
    *,
    native_bin: str | None = "/usr/local/bin/plotato-view",
) -> list[_FakePopen]:
    """Patch ZMQ detection, native binary lookup, and `subprocess.Popen`."""
    spawned: list[_FakePopen] = []

    def _fake_popen(
        cmd: list[str],
        *,
        start_new_session: bool = False,
        close_fds: bool = True,
        **_kwargs: Any,
    ) -> _FakePopen:
        proc = _FakePopen(
            cmd,
            start_new_session=start_new_session,
            close_fds=close_fds,
        )
        spawned.append(proc)
        return proc

    monkeypatch.setattr(figure_mod, "_is_zmq_notebook_kernel", lambda: False)
    monkeypatch.setattr(viewer_mod, "_find_native_viewer_binary", lambda: native_bin)
    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    return spawned


def _extract_series_labels(spec_doc: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    for ax_doc in spec_doc.get("axes", []):
        for s in ax_doc.get("series", []):
            if not isinstance(s, dict):
                continue
            for body in s.values():
                if isinstance(body, dict) and isinstance(body.get("label"), str):
                    labels.append(body["label"])
    return labels


def _count_series_kinds(spec_doc: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ax_doc in spec_doc.get("axes", []):
        for s in ax_doc.get("series", []):
            if isinstance(s, dict):
                for kind in s:
                    counts[kind] = counts.get(kind, 0) + 1
    return counts


def test_ion_ioff_isinteractive() -> None:
    """`ion()`, `ioff()`, and `isinteractive()` toggle global interactive mode cleanly."""
    prev = plt.isinteractive()
    try:
        plt.ioff()
        assert plt.isinteractive() is False
        plt.ion()
        assert plt.isinteractive() is True
        plt.ioff()
        assert plt.isinteractive() is False
    finally:
        if prev:
            plt.ion()
        else:
            plt.ioff()


def test_show_defaults_nonblocking_in_interactive_terminal_and_ion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fig.show()` defaults to non-blocking `--watch --cleanup-on-exit` when `sys.ps1` or `ion()` is active."""
    spawned = _patch_non_zmq_popen(monkeypatch)
    prev_interactive = plt.isinteractive()
    prev_mode = plt.get_show_mode()
    plt.set_show_mode("auto")
    plt.ioff()
    try:
        # 1. Interactive terminal via sys.ps1
        monkeypatch.setattr(sys, "ps1", ">>> ", raising=False)
        fig1, ax1 = plt.subplots()
        ax1.plot([0, 1], [0, 1])
        fig1.show(title="REPL Window")
        try:
            assert len(spawned) == 1
            proc1 = spawned[0]
            assert proc1.start_new_session is True
            assert proc1.wait_calls == 0
            assert "--watch" in proc1.cmd
            assert "--cleanup-on-exit" in proc1.cmd
            assert "--title" in proc1.cmd
            assert "REPL Window" in proc1.cmd
            assert fig1._live_viewer is not None
            assert fig1._live_viewer.spec_path.is_file()
        finally:
            fig1.close()

        # 2. Interactive mode via plt.ion() (without sys.ps1)
        monkeypatch.delattr(sys, "ps1", raising=False)
        plt.ion()
        fig2, ax2 = plt.subplots()
        ax2.plot([0, 1], [1, 2])
        fig2.show()
        try:
            assert len(spawned) == 2
            proc2 = spawned[1]
            assert proc2.start_new_session is True
            assert proc2.wait_calls == 0
            assert "--watch" in proc2.cmd
            assert "--cleanup-on-exit" in proc2.cmd
            assert fig2._live_viewer is not None
        finally:
            fig2.close()

        # 3. Fallback to `python -m plotato.viewer` when native binary is unavailable
        monkeypatch.setattr(viewer_mod, "_find_native_viewer_binary", lambda: None)
        fig3, ax3 = plt.subplots()
        ax3.plot([0, 1], [2, 3])
        fig3.show(block=False)
        try:
            assert len(spawned) == 3
            proc3 = spawned[2]
            assert proc3.cmd[:3] == [sys.executable, "-m", "plotato.viewer"]
            assert "--watch" in proc3.cmd
            assert "--cleanup-on-exit" in proc3.cmd
        finally:
            fig3.close()
    finally:
        plt.set_show_mode(prev_mode)
        if prev_interactive:
            plt.ion()
        else:
            plt.ioff()


def test_live_auto_updates_watched_json_and_zero_overhead_when_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutations after `fig.show(block=False)` atomically update the watched JSON spec."""
    spawned = _patch_non_zmq_popen(monkeypatch)
    prev_mode = plt.get_show_mode()
    plt.set_show_mode("auto")
    try:
        fig, ax = plt.subplots()

        # Zero overhead before opening a live window
        assert fig._live_viewer is None
        assert not isinstance(fig._handle, figure_mod._LiveSyncHandle)
        assert not isinstance(ax._handle, figure_mod._LiveSyncHandle)

        ax.plot([0, 1, 2], [0, 1, 4], label="initial")
        fig.show(block=False)
        assert len(spawned) == 1
        assert fig._live_viewer is not None
        spec_path = fig._live_viewer.spec_path
        assert isinstance(fig._handle, figure_mod._LiveSyncHandle)
        assert isinstance(ax._handle, figure_mod._LiveSyncHandle)
        assert isinstance(fig.handle, figure_mod.FigureHandle)

        doc0 = json.loads(spec_path.read_text(encoding="utf-8"))
        assert "initial" in _extract_series_labels(doc0)

        # 1. ax.plot(...)
        ax.plot([0, 1, 2], [2, 3, 5], label="live_line")
        doc1 = json.loads(spec_path.read_text(encoding="utf-8"))
        assert "live_line" in _extract_series_labels(doc1)
        assert not spec_path.with_suffix(".json.tmp").exists()

        # 2. ax.scatter(...)
        ax.scatter([0.5, 1.5], [1.0, 2.0], label="live_scatter")
        doc2 = json.loads(spec_path.read_text(encoding="utf-8"))
        assert "live_scatter" in _extract_series_labels(doc2)
        assert _count_series_kinds(doc2).get("Scatter", 0) >= 1

        # 3. ax.format(title="Live Title")
        ax.format(title="Live Title", xlabel="X Live")
        doc3 = json.loads(spec_path.read_text(encoding="utf-8"))
        assert doc3["axes"][0]["config"].get("title") == "Live Title"
        assert doc3["axes"][0]["config"].get("xlabel") == "X Live"

        # 4. ax.fixed_points(...)
        count_before_fp = len(doc3["axes"][0].get("series", []))
        ax.fixed_points(
            [-1.0, 0.0, 1.0], [0.0, 0.0, 0.0], ["stable", "unstable", "stable"]
        )
        doc4 = json.loads(spec_path.read_text(encoding="utf-8"))
        assert len(doc4["axes"][0].get("series", [])) > count_before_fp

        # 5. fig.suptitle(...)
        fig.suptitle("Live Figure Suptitle")
        doc5 = json.loads(spec_path.read_text(encoding="utf-8"))
        assert doc5.get("suptitle") == "Live Figure Suptitle"

        # 6. Explicit refresh() & canvas.draw() / draw_idle()
        assert fig.refresh() is fig
        fig.canvas.draw()
        fig.canvas.draw_idle()
        assert len(spawned) == 1

        # 7. Closing unwraps handle back to zero-overhead raw FigureHandle and removes file
        plt.close(fig)
        assert spawned[0].terminated is True
        assert not spec_path.exists()
        assert fig._live_viewer is None
        assert not isinstance(fig._handle, figure_mod._LiveSyncHandle)
        assert not isinstance(ax._handle, figure_mod._LiveSyncHandle)
    finally:
        plt.set_show_mode(prev_mode)


def test_show_reuses_live_window_and_respawns_after_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling `fig.show(block=False)` reuses an alive window and respawns if the process exited."""
    spawned = _patch_non_zmq_popen(monkeypatch)
    prev_mode = plt.get_show_mode()
    plt.set_show_mode("auto")
    try:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], label="first")
        fig.show(block=False)
        assert len(spawned) == 1
        assert fig._live_viewer is not None
        first_spec_path = fig._live_viewer.spec_path

        # Calling show(block=False) again while alive updates in-place (no 2nd process)
        ax.format(title="Updated Before Reshow")
        fig.show(block=False)
        assert len(spawned) == 1
        doc_reused = json.loads(first_spec_path.read_text(encoding="utf-8"))
        assert doc_reused["axes"][0]["config"].get("title") == "Updated Before Reshow"

        # Simulate the user closing the viewer window (`poll() == 0`)
        spawned[0].returncode = 0
        assert fig._live_viewer.is_alive() is False

        # Subsequent mutation detaches live sync cleanly without crashing
        ax.format(title="After Window Closed")
        assert fig._live_viewer is None
        assert not isinstance(fig._handle, figure_mod._LiveSyncHandle)

        # Calling show(block=False) again spawns a fresh live window with the latest state
        fig.show(block=False)
        assert len(spawned) == 2
        assert fig._live_viewer is not None
        assert fig._live_viewer.is_alive() is True
        second_spec_path = fig._live_viewer.spec_path
        doc_respawned = json.loads(second_spec_path.read_text(encoding="utf-8"))
        assert doc_respawned["axes"][0]["config"].get("title") == "After Window Closed"

        # Also test respawning directly when poll() == 0 without an intervening mutation
        spawned[1].returncode = 0
        fig.show(block=False)
        assert len(spawned) == 3
        assert fig._live_viewer is not None
        assert fig._live_viewer.is_alive() is True

        fig.close()
        for p in (first_spec_path, second_spec_path):
            p.unlink(missing_ok=True)
    finally:
        plt.set_show_mode(prev_mode)


def test_viewer_cli_accepts_watch_and_cleanup_on_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`plotato.viewer.main()` accepts `--watch` and `--cleanup-on-exit` gracefully."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    spec_file = tmp_path / "live_spec.json"
    spec_file.write_text(fig.to_json(), encoding="utf-8")

    shown_titles: list[str | None] = []

    class _FakeHandle:
        @classmethod
        def from_json(cls, _spec: str) -> _FakeHandle:
            return cls()

        def show(self, title: str | None = None) -> None:
            assert spec_file.exists(), "--watch must not delete file before show()"
            shown_titles.append(title)

    import plotato._plotato as plotato_ext

    monkeypatch.setattr(plotato_ext, "FigureHandle", _FakeHandle)

    viewer_mod.main(
        [str(spec_file), "--watch", "--cleanup-on-exit", "--title", "CLI Live"]
    )
    assert shown_titles == ["CLI Live"]
    assert not spec_file.exists()
