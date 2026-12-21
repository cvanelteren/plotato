"""Standalone non-blocking GPUI viewer launcher for Plotato.

Invoked automatically by ``fig.show(window=True, block=False)`` and ``%plotato gpui``
so Zed REPL / Jupyter / IPython kernels stay responsive and can open multiple
simultaneous 120 FPS ``gpui 0.3`` desktop windows.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path


def _find_native_viewer_binary() -> str | None:
    """Locate the standalone pure-Rust `plotato-view` binary.

    Using the standalone binary avoids conda/micromamba `libEGL.so.1` RPATH conflicts
    with system GLVND Wayland/X11 drivers on Linux.
    """
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "bin" / "plotato-view",
        pkg_dir.parent.parent / "target" / "release" / "plotato-view",
        pkg_dir.parent.parent / "target" / "debug" / "plotato-view",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    found = shutil.which("plotato-view")
    return found


class LiveViewerSession:
    """Handle to a running live-updating GPUI viewer process watching a JSON spec file."""

    def __init__(
        self,
        proc: subprocess.Popen[bytes],
        spec_path: str | Path,
        title: str | None = None,
    ) -> None:
        self.proc: subprocess.Popen[bytes] = proc
        self.spec_path: Path = Path(spec_path)
        self.title: str | None = title

    def is_alive(self) -> bool:
        """Return ``True`` while the viewer subprocess is still running."""
        return self.proc.poll() is None

    def update(self, spec_json: str) -> bool:
        """Atomically overwrite the watched JSON spec file if the viewer is still alive."""
        if not self.is_alive():
            return False
        tmp_path = self.spec_path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(spec_json, encoding="utf-8")
            os.replace(tmp_path, self.spec_path)
        except OSError:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            return False
        return True

    def close(self) -> None:
        """Terminate the live viewer subprocess (if running) and remove its temporary spec file."""
        if self.is_alive():
            try:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=1.0)
                except Exception:
                    self.proc.kill()
            except OSError:
                pass
        for path in (self.spec_path, self.spec_path.with_suffix(".json.tmp")):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def launch_detached_window(
    spec_json: str,
    title: str | None = None,
    *,
    detached: bool = True,
) -> subprocess.Popen[bytes]:
    """Serialize `spec_json` to a temporary file and spawn a GPUI viewer process."""
    fd, tmp_path = tempfile.mkstemp(prefix="plotato_fig_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(spec_json)

    native_bin = _find_native_viewer_binary()
    if native_bin is not None:
        cmd = [native_bin, tmp_path, "--delete"]
    else:
        cmd = [sys.executable, "-m", "plotato.viewer", tmp_path, "--delete"]
    if title:
        cmd.extend(["--title", title])

    return subprocess.Popen(
        cmd,
        start_new_session=detached,
        close_fds=True,
    )


def launch_live_window(
    spec_json: str,
    title: str | None = None,
    *,
    detached: bool = True,
) -> LiveViewerSession:
    """Serialize `spec_json` to a watched temp file and spawn a live-updating GPUI viewer."""
    fd, tmp_path = tempfile.mkstemp(prefix="plotato_live_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(spec_json)

    native_bin = _find_native_viewer_binary()
    if native_bin is not None:
        cmd = [native_bin, tmp_path, "--watch", "--cleanup-on-exit"]
    else:
        cmd = [
            sys.executable,
            "-m",
            "plotato.viewer",
            tmp_path,
            "--watch",
            "--cleanup-on-exit",
        ]
    if title:
        cmd.extend(["--title", title])

    proc = subprocess.Popen(
        cmd,
        start_new_session=detached,
        close_fds=True,
    )
    return LiveViewerSession(proc=proc, spec_path=Path(tmp_path), title=title)


_ORIG_LAUNCH_DETACHED_WINDOW = launch_detached_window
_ORIG_LAUNCH_LIVE_WINDOW = launch_live_window


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Open a Plotato JSON figure in a native gpui window."
    )
    parser.add_argument("spec_path", help="Path to serialized FigureSpec JSON file")
    parser.add_argument("--title", default=None, help="Optional window title")
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Delete spec_path immediately after loading into memory",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Watch spec_path for live updates",
    )
    parser.add_argument(
        "--cleanup-on-exit",
        action="store_true",
        help="Delete spec_path when the viewer exits",
    )
    args = parser.parse_args(argv)

    path = Path(args.spec_path)
    spec_json = path.read_text(encoding="utf-8")
    if args.delete and not args.watch:
        try:
            path.unlink()
        except OSError:
            pass

    # Restore default SIGINT so Ctrl+C immediately closes the viewer process cleanly.
    try:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    except (ValueError, OSError):
        pass

    from ._plotato import FigureHandle

    try:
        handle = FigureHandle.from_json(spec_json)
        handle.show(title=args.title)
    finally:
        if args.cleanup_on_exit:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == "__main__":
    main()
