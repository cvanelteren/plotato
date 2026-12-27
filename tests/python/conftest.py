"""Pytest configuration for Plotato Python tests."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

# Isolate automated tests from developer-local ~/.plotatorc / ~/.ultraplotrc files.
# Individual rc-file tests explicitly clear PLOTATO_NO_RC via monkeypatch.
os.environ.setdefault("PLOTATO_NO_RC", "1")

# Ensure sibling helper imports (`from _helpers import ...`) work from nested test dirs.
_TESTS_PY_DIR = str(Path(__file__).resolve().parent)
if _TESTS_PY_DIR not in sys.path:
    sys.path.insert(0, _TESTS_PY_DIR)


@pytest.fixture(autouse=True)
def _reset_rc_and_backend() -> Iterator[None]:
    """Restore rc and active backend state around every test."""
    from plotato import backends
    from plotato.rc import rc

    prev_backend = backends.get_backend()
    rc.reset()
    backends.set_backend("wgpu")
    rc._explicit.discard("backend")
    try:
        yield
    finally:
        rc.reset()
        if prev_backend in backends.list_backends():
            backends.set_backend(prev_backend)
        else:
            backends.set_backend("wgpu")
        rc._explicit.discard("backend")
