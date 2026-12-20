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
    args = parser.parse_args(argv)

    path = Path(args.spec_path)
    spec_json = path.read_text(encoding="utf-8")
    if args.delete:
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

    handle = FigureHandle.from_json(spec_json)
    handle.show(title=args.title)


if __name__ == "__main__":
    main()
