"""Regression tests for sub-axes legend anchoring, em-scaled spacing, and per-row heights."""

from __future__ import annotations

import re

import numpy as np
import pytest

import plotato as plt

_LEGEND_FRAME_RE = re.compile(
    r'<rect x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)"'
    r'[^>]*fill="#ffffff"[^>]*fill-opacity="0\.800"[^>]*/>'
)
_TEXT_Y_RE = re.compile(
    r'<text x="([^"]+)" y="([^"]+)"[^>]*font-size="([^"]+)"[^>]*>([^<]+)'
)


def _legend_rects(svg: str) -> list[tuple[float, float, float, float]]:
    return [
        (float(x), float(y), float(w), float(h))
        for x, y, w, h in _LEGEND_FRAME_RE.findall(svg)
    ]


def _rects_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def test_add_axes_four_panel_legends_anchor_to_own_axes() -> None:
    plt.rc.reset()
    fig = plt.figure(figsize=(8.0, 6.0), dpi=150)
    x = np.linspace(0.0, 6.0, 40)
    panel_rects = [
        [0.08, 0.56, 0.38, 0.36],
        [0.54, 0.56, 0.38, 0.36],
        [0.08, 0.10, 0.38, 0.36],
        [0.54, 0.10, 0.38, 0.36],
    ]
    for i, rect in enumerate(panel_rects):
        ax = fig.add_axes(rect)
        ax.plot(x, np.sin(x), label=f"P{i} sin")
        ax.plot(x, np.cos(x), label=f"P{i} cos")
        ax.legend(loc="ur", fontsize=6.5, frameon=True)

    svg = fig.to_svg()
    vb = re.search(r'viewBox="0 0 ([^ ]+) ([^"]+)"', svg)
    assert vb is not None
    fig_w, fig_h = float(vb.group(1)), float(vb.group(2))

    legs = _legend_rects(svg)
    assert len(legs) == 4
    for i, (rect, leg) in enumerate(zip(panel_rects, legs)):
        px0 = rect[0] * fig_w
        px1 = (rect[0] + rect[2]) * fig_w
        py0 = (1.0 - rect[1] - rect[3]) * fig_h
        py1 = (1.0 - rect[1]) * fig_h
        lx, ly, lw, lh = leg
        assert lx >= px0 - 1.0 and lx + lw <= px1 + 1.0, (i, leg, (px0, px1))
        assert ly >= py0 - 1.0 and ly + lh <= py1 + 1.0, (i, leg, (py0, py1))
    for i in range(4):
        for j in range(i + 1, 4):
            assert not _rects_overlap(legs[i], legs[j])


def test_inset_axes_legend_anchors_inside_inset() -> None:
    plt.rc.reset()
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    x = np.linspace(0.0, 4.0, 30)
    ax.plot(x, x, label="Main")
    ins = ax.inset_axes([0.06, 0.52, 0.42, 0.42], indicate_zoom=False)
    ins.plot(x, x**2, label="Inset curve")
    ins.legend(loc="ur", fontsize=6.5, frameon=True)

    svg = fig.to_svg()
    vb = re.search(r'viewBox="0 0 ([^ ]+) ([^"]+)"', svg)
    assert vb is not None
    fig_w = float(vb.group(1))
    legs = _legend_rects(svg)
    assert len(legs) == 1
    lx, _ly, lw, _lh = legs[0]
    # Inset lies in the left half of the host axes; its legend must stay in the left half.
    assert lx + lw < 0.60 * fig_w


def test_legend_em_scaled_defaults_and_kwargs() -> None:
    plt.rc.reset()
    x = np.linspace(0.0, 5.0, 30)

    def _make_rect(
        *,
        fontsize: float = 8.0,
        ncols: int = 1,
        on_fig: bool = False,
        **kw: float | str,
    ) -> tuple[float, float, float, float]:
        fig, ax = plt.subplots(figsize=(5.0, 3.5))
        ax.plot(x, np.sin(x), label="Alpha")
        ax.plot(x, np.cos(x), label="Beta")
        if on_fig:
            fig.legend(loc="b", fontsize=fontsize, ncols=ncols, frameon=True, **kw)
        else:
            ax.legend(loc="ur", fontsize=fontsize, ncols=ncols, frameon=True, **kw)
        legs = _legend_rects(fig.to_svg())
        assert len(legs) == 1
        return legs[0]

    base = _make_rect(fontsize=8.0)
    tight_bp = _make_rect(fontsize=8.0, borderpad=0.1)
    wide_bp = _make_rect(fontsize=8.0, borderpad=1.0)
    assert tight_bp[2] < base[2] < wide_bp[2]
    assert tight_bp[3] < base[3] < wide_bp[3]
    # Exact delta: 2 * (1.0 - 0.1) * 8.0 = 14.4 pt
    assert wide_bp[2] - tight_bp[2] == pytest.approx(14.4, abs=0.05)

    short_hl = _make_rect(fontsize=8.0, handlelength=0.6)
    long_hl = _make_rect(fontsize=8.0, handlelength=2.6)
    assert long_hl[2] - short_hl[2] == pytest.approx(16.0, abs=0.05)

    tight_htp = _make_rect(fontsize=8.0, handletextpad=0.1)
    wide_htp = _make_rect(fontsize=8.0, handletextpad=1.1)
    assert wide_htp[2] - tight_htp[2] == pytest.approx(8.0, abs=0.05)

    tight_ls = _make_rect(fontsize=8.0, labelspacing=0.1)
    wide_ls = _make_rect(fontsize=8.0, labelspacing=1.1)
    assert wide_ls[3] - tight_ls[3] == pytest.approx(8.0, abs=0.05)

    # Outer/inset pad must NOT inflate interior legend box width
    padded = _make_rect(fontsize=8.0, pad="14pt")
    assert padded[2] == pytest.approx(base[2], abs=0.05)
    assert padded[0] < base[0] - 5.0

    # Figure.legend also forwards spacing kwargs
    fig_tight = _make_rect(
        fontsize=8.0, ncols=2, on_fig=True, borderpad=0.1, handlelength=0.8
    )
    fig_wide = _make_rect(
        fontsize=8.0, ncols=2, on_fig=True, borderpad=0.9, handlelength=2.0
    )
    assert fig_wide[2] > fig_tight[2] + 20.0


def test_legend_rc_spacing_keys_sync_to_layout() -> None:
    plt.rc.reset()
    x = np.linspace(0.0, 5.0, 20)

    def _box(rc_overrides: dict[str, float]) -> tuple[float, float, float, float]:
        with plt.rc.context(rc_overrides):
            fig, ax = plt.subplots(figsize=(5.0, 3.5))
            ax.plot(x, np.sin(x), label="Alpha")
            ax.plot(x, np.cos(x), label="Beta")
            ax.plot(x, np.sin(2.0 * x), label="Gamma")
            ax.legend(loc="ur", ncols=2, frameon=True)
            legs = _legend_rects(fig.to_svg())
            assert len(legs) == 1
            return legs[0]

    base = _box({})
    assert _box({"legend.borderpad": 0.1})[2] < base[2] - 4.0
    assert _box({"legend.handlelength": 0.6})[2] < base[2] - 12.0
    assert _box({"legend.handletextpad": 0.1})[2] < base[2] - 5.0
    assert _box({"legend.labelspacing": 0.1})[3] < base[3] - 2.5
    assert _box({"legend.columnspacing": 0.3})[2] < base[2] - 8.0


def test_legend_per_row_heights_mixed_plain_and_frac_mathtext() -> None:
    plt.rc.reset()
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    x = np.linspace(0.0, 5.0, 20)
    labels = [
        "Observed $P(k)$",
        "Null $\\lambda = 0.42$",
        "$R^2 = 0.98$",
        "$\\alpha_{\\mathrm{eff}} = 1.7$",
        "$\\frac{1}{N}\\sum x_i$",
        "$x_{\\mathrm{crit}}^*$",
    ]
    for i, lbl in enumerate(labels):
        ax.plot(x, np.sin(x + i), label=lbl)
    ax.legend(loc="ur", fontsize=7.5, frameon=True)
    svg = fig.to_svg()
    legs = _legend_rects(svg)
    assert len(legs) == 1
    _lx, _ly, _lw, lh = legs[0]
    # Uniform max-row height was ~108.6 pt; per-row heights keep it compact (~76-82 pt).
    assert lh < 86.0
