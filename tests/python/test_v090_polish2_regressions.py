"""Regression tests for v0.9.0 PR-POLISH-2 dogfooded bugs."""

from __future__ import annotations

import re

import numpy as np
import plotato as plt
import pytest


def test_svg_inset_axes_clip_paths_resolve_to_defs() -> None:
    """Every SVG `clip-path="url(#...)"` in regular and figure insets resolves to `<clipPath id="...">`."""
    x = np.linspace(0.0, 10.0, 80)
    fig, ax = plt.subplots(refwidth=4.5, refheight=3.0)
    ax.plot(x, np.sin(x), color="#1b6ca8")

    # Axes-relative inset
    iax = ax.inset([0.55, 0.55, 0.35, 0.35], transform="axes", zoom=True)
    iax.plot(x, np.sin(x), color="#c0392b")
    iax.format(xlim=(1.0, 3.0), ylim=(0.4, 1.05))

    # Figure-relative inset (previously emitted dangling `url(#ax-0-i1)` without `clip-`)
    fax = ax.inset([0.14, 0.58, 0.24, 0.24], transform="figure", zoom=False)
    fax.plot(x, np.cos(x), color="#0f766e")

    svg = fig.to_svg()
    defined = set(re.findall(r'<clipPath\s+id="([^"]+)"', svg))
    referenced = re.findall(r'clip-path="url\(#([^)]+)\)"', svg)

    assert "clip-ax-0-i0" in defined
    assert "clip-ax-0-i1" in defined
    assert "clip-ax-0-i0" in referenced
    assert "clip-ax-0-i1" in referenced
    missing = [cid for cid in referenced if cid not in defined]
    assert missing == [], (
        f"Dangling SVG clip-path refs: {missing} (defined={sorted(defined)})"
    )


def test_fill_between_accepts_float_zorder() -> None:
    """`ax.fill_between` and PyO3 `add_fill_between` accept float `zorder` like `plot`/`scatter`."""
    x = np.linspace(0.0, 6.0, 50)
    y1 = np.sin(x) + 0.3
    y2 = np.sin(x) - 0.3

    fig, ax = plt.subplots(refwidth=4.0, refheight=2.6)
    ax.fill_between(x, y1, y2, color="#2563eb", alpha=0.25, zorder=2.5, label="Band")
    ax.fill_between(
        x,
        y1 + 0.5,
        y2 + 0.5,
        where=x > 2.0,
        color="#dc2626",
        alpha=0.2,
        zorder=1.2,
    )
    ax.plot(x, np.sin(x), color="#1e293b", zorder=3.5)

    # Also verify direct PyO3 handle call accepts float zorder
    ax._handle.add_fill_between(ax._id, x, y1, y2=y2, zorder=4.7)

    svg = fig.to_svg()
    assert svg.startswith("<svg")

    with pytest.raises(ValueError, match="finite"):
        ax._handle.add_fill_between(ax._id, x, y1, y2=y2, zorder=float("nan"))
