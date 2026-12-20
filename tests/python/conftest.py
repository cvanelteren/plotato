"""Pytest configuration for Plotato Python tests."""

from __future__ import annotations

import os

# Isolate automated tests from developer-local ~/.plotatorc / ~/.ultraplotrc files.
# Individual rc-file tests explicitly clear PLOTATO_NO_RC via monkeypatch.
os.environ.setdefault("PLOTATO_NO_RC", "1")
