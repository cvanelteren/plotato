"""Regression tests ensuring hot-path rendering avoids full-spec JSON roundtrips."""

from __future__ import annotations

import numpy as np

import plotato as pl
from plotato.rc import rc


class _CountingHandleProxy:
    """Delegate all FigureHandle calls while counting `to_json()` invocations."""

    def __init__(self, inner: object) -> None:
        self._inner = inner
        self.to_json_calls = 0

    def to_json(self) -> str:
        self.to_json_calls += 1
        return self._inner.to_json()  # type: ignore[attr-defined]

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)


def _attach_counter(fig: pl.Figure) -> _CountingHandleProxy:
    proxy = _CountingHandleProxy(fig._handle)
    fig._handle = proxy  # type: ignore[assignment]
    for ax in fig._axes:
        ax._handle = proxy  # type: ignore[assignment]
    return proxy


def test_standard_render_paths_do_not_call_to_json() -> None:
    x = np.linspace(0.0, 6.28, 64)

    # Multi-subplot 2x2 with legends and suptitle
    fig, axs = pl.subplots(2, 2, share=False)
    counter = _attach_counter(fig)
    for ax in axs:
        ax.plot(x, np.sin(x), label="sin")
        ax.plot(x, np.cos(x), label="cos")
        ax.legend(loc="ur")
    fig.format(suptitle="No JSON roundtrip")
    assert "<svg" in fig.to_svg()
    assert counter.to_json_calls == 0

    # Geo Robinson with coast=True (transparent land handled in Rust)
    fig_geo, ax_geo = pl.subplots(proj="robin")
    counter_geo = _attach_counter(fig_geo)
    ax_geo.format(coast=True, lonlines=60.0, latlines=30.0, title="Geo")
    assert "<svg" in fig_geo.to_svg()
    assert counter_geo.to_json_calls == 0

    # Replacing an existing legend at the same location stays in Rust
    fig_rep, ax_rep = pl.subplots()
    counter_rep = _attach_counter(fig_rep)
    ax_rep.plot(x, np.sin(x), label="a")
    ax_rep.legend(loc="ul")
    ax_rep.legend(loc="ul")
    assert "<svg" in fig_rep.to_svg()
    assert counter_rep.to_json_calls == 0


def test_fast_rust_getters_match_spec_state() -> None:
    fig, ax = pl.subplots(dpi=120)
    assert ax.projection == "cartesian2d"
    assert fig._handle.dpi() == 120.0
    assert not fig._handle.has_suptitle()
    assert ax._current_series_count() == 0
    assert fig._handle.axes_labels(ax._id) == (None, None)

    ax.plot([0.0, 1.0], [1.0, 2.0], label="line")
    ax.format(xlabel="X", ylabel="Y")
    fig.format(suptitle="Title")

    assert ax._current_series_count() == 1
    assert fig._handle.axes_labels(ax._id) == ("X", "Y")
    assert fig._handle.has_suptitle()
    assert not fig._auto_legend_needs_python_collection([ax._id])


def test_rc_theme_override_cache_invalidation() -> None:
    rc.reset()
    try:
        base = rc.to_theme_override()
        assert base == {}
        # Mutating caller dict must not poison the cached snapshot.
        base["font_size"] = 999.0
        assert rc.to_theme_override() == {}

        rc["font.size"] = 12.0
        assert rc.to_theme_override().get("font_size") == 12.0

        with rc.context({"axes.linewidth": 1.75}):
            ov = rc.to_theme_override()
            assert ov.get("font_size") == 12.0
            assert ov.get("axes_linewidth") == 1.75

        after_ctx = rc.to_theme_override()
        assert after_ctx.get("font_size") == 12.0
        assert "axes_linewidth" not in after_ctx

        rc.reset()
        assert rc.to_theme_override() == {}
    finally:
        rc.reset()
