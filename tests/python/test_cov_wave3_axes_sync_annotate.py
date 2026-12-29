"""Wave 3 behavioral tests for axes sync, guides, and annotation style/sync helpers."""

from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace

import numpy as np
import pytest

import plotato as plt
from plotato._annotate_helpers_style import (
    _active_font_family_for_axes,
    _active_text_mode_for_axes,
    _estimate_rust_text_size_pt,
    _parse_style_spec,
    _trim_polyline,
)
from plotato._annotate_helpers_sync import (
    sync_blended_annotations_in_spec,
    sync_custom_arrows_in_handle,
    sync_custom_arrows_in_spec,
)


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


def test_axes_core_sync_cmap_cycle_pint_and_datetime_guides() -> None:
    """Axes sync handles single-color colormaps, cycle specs, Pint unit conversion, and datetime ticks."""
    import pint

    ureg = pint.UnitRegistry()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))

    # Plot two Pint series in compatible units (meters then centimeters) -> auto-converted
    x_m = np.array([1.0, 2.0, 3.0]) * ureg.meter
    y_m = np.array([10.0, 20.0, 15.0]) * ureg.meter
    x_cm = np.array([150.0, 250.0, 350.0]) * ureg.centimeter
    y_cm = np.array([1200.0, 1800.0, 1400.0]) * ureg.centimeter
    ax.plot(x_m, y_m, label="Meters")
    ax.plot(x_cm, y_cm, label="Centimeters")

    # Incompatible Pint unit falls back without raising
    y_sec = np.array([5.0, 6.0, 7.0]) * ureg.second
    ax.plot(x_m, y_sec, label="Fallback")

    # Single-color colormap resolution and custom cycle resolution
    cname = ax._register_cmap("#2563eb")
    assert isinstance(cname, str) and len(cname) > 0
    cyc_entries = ax._resolve_call_cycle_entries("viridis", n_items=4)
    assert cyc_entries is not None and len(cyc_entries[0]) >= 4
    cyc_kw = ax._resolve_call_cycle(None, cycle_kw={"colors": ["#111111", "#222222"]})
    assert cyc_kw is not None and len(cyc_kw) == 2

    # Auto-reverse x/y toggle when plotting descending then ascending arrays on a fresh axes
    _fig_rev, ax_rev = plt.subplots()
    ax_rev._maybe_auto_reverse(
        x_arr=np.array([5.0, 3.0, 1.0]), y_arr=np.array([9.0, 4.0, 1.0])
    )
    assert ax_rev._auto_inverted_x is True and ax_rev._auto_inverted_y is True
    ax_rev._maybe_auto_reverse(
        x_arr=np.array([1.0, 3.0, 5.0]), y_arr=np.array([1.0, 4.0, 9.0])
    )
    assert ax_rev._auto_inverted_x is False and ax_rev._auto_inverted_y is False

    # Datetime axes with explicit xaxis date formatter and long labels triggering rotation
    fig_dt, ax_dt = plt.subplots(figsize=(5.5, 3.2))
    dates = [dt.datetime(2025, 1, 1) + dt.timedelta(days=15 * i) for i in range(8)]
    ax_dt.xaxis.set_major_formatter(plt.DateFormatter("%Y-%m-%d %H:%M"))
    ax_dt.plot(dates, np.linspace(1.0, 8.0, 8), label="Series")
    svg_dt = fig_dt.to_svg()
    assert "2025-01" in svg_dt

    # Color norm metadata forwarding via scatter + LogNorm
    fig_n, ax_n = plt.subplots(figsize=(4.5, 3.2))
    ax_n.scatter(
        [1, 2, 3],
        [1, 2, 3],
        c=[1.0, 10.0, 100.0],
        norm=plt.LogNorm(vmin=1.0, vmax=100.0),
    )
    assert ax_n._color_norm_kind == "log"
    svg_n = fig_n.to_svg()
    assert svg_n.startswith("<svg") and "<circle" in svg_n


def test_annotate_helpers_style_text_metrics_and_polyline_shrink(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Annotation style helpers cover fallback text measurement, polyline shrinking, and axes font queries."""
    assert _parse_style_spec("", default_name="simple") == ("simple", {})
    name, params = _parse_style_spec("arc3,rad=0.25", default_name="arc3")
    assert name == "arc3" and params["rad"] == pytest.approx(0.25)

    # Polyline trimming edge cases: <2 points, zero length, over-trimmed (collapses to 2 points)
    p1 = np.array([[1.0, 2.0]])
    np.testing.assert_allclose(_trim_polyline(p1, 2.0, 2.0), p1)
    p0 = np.array([[1.0, 1.0], [1.0, 1.0]])
    np.testing.assert_allclose(_trim_polyline(p0, 2.0, 2.0), p0)
    p_short = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    assert _trim_polyline(p_short, 2.0, 2.0).shape == (3, 2)
    p_two = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert _trim_polyline(p_two, 2.0, 2.0).shape == (2, 2)

    # Exercise heuristic fallback in _estimate_rust_text_size_pt when native measure raises
    import plotato._plotato as native_mod

    monkeypatch.setattr(
        native_mod,
        "measure_text_pt",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no font")),
        raising=False,
    )
    w_pt, h_pt = _estimate_rust_text_size_pt(
        "Wide MW 123° [fjrt] ilI!\nSecond line", 10.0, bold=True
    )
    assert w_pt > 40.0 and h_pt >= 20.0
    w_empty, h_empty = _estimate_rust_text_size_pt("", 10.0)
    assert w_empty == 0.0 and h_empty == 10.0

    # Axes font family and text mode queries (including rc list fallback and broken handle fallback)
    fig, ax = plt.subplots()
    assert _active_text_mode_for_axes(ax) in ("mathtext", "typst", "plain")
    with plt.rc.context({"font.family": ["DejaVu Sans", "Liberation Sans"]}):
        ff = _active_font_family_for_axes(ax)
        assert isinstance(ff, str) and len(ff) > 0

    broken_ax = SimpleNamespace(
        _handle=SimpleNamespace(spec_meta_json=lambda: "{bad"), _id=0
    )
    assert _active_text_mode_for_axes(broken_ax) == "mathtext"
    with plt.rc.context({"font.family": ["Arial", "Helvetica"]}):
        assert _active_font_family_for_axes(broken_ax) == "Arial, Helvetica"


def test_annotate_helpers_sync_custom_arrows_and_blended_annotations() -> None:
    """Custom arrow sync and blended annotation sync (spec + handle) update geometry and handle edge cases."""
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    ax.plot([0.0, 10.0], [0.0, 100.0])

    # Blended-coordinate annotation (x in data, y in axes fraction)
    ax.annotate(
        "Blended Note",
        xy=(5.0, 0.85),
        xycoords=("data", "axes fraction"),
    )
    ax.annotate(
        "Peak",
        xy=(5.0, 0.85),
        xycoords=("data", "axes fraction"),
        xytext=(2.0, 0.5),
        textcoords=("data", "axes fraction"),
        arrowprops={
            "arrowstyle": "->",
            "connectionstyle": "arc3,rad=0.2",
            "color": "#dc2626",
        },
    )
    # Custom curved arrow in data coords
    ax.annotate(
        "Target",
        xy=(8.0, 80.0),
        xytext=(3.0, 20.0),
        arrowprops={
            "arrowstyle": "<|-|>",
            "connectionstyle": "angle3,angleA=0,angleB=90",
            "color": "#2563eb",
        },
    )

    # Reset layout keys and run both spec and handle syncs
    spec_doc = json.loads(fig._handle.to_json())
    blended_recs = getattr(ax, "_blended_annotations", [])
    if blended_recs:
        for rec in blended_recs:
            rec["layout_key"] = None
        assert sync_blended_annotations_in_spec(fig, spec_doc) is True

    meta_doc = json.loads(fig._handle.spec_meta_json())
    for rec in getattr(ax, "_custom_arrows", []):
        rec["layout_key"] = None
    assert sync_custom_arrows_in_handle(fig, meta_doc) is True

    for rec in getattr(ax, "_custom_arrows", []):
        rec["layout_key"] = None
    assert sync_custom_arrows_in_spec(fig, spec_doc) is True

    svg = fig.to_svg()
    assert "Peak" in svg and "Target" in svg

    # Defensive empty / missing-handle / bad-layout returns False cleanly
    empty_fig = SimpleNamespace(_handle=None, _axes=[])
    assert sync_blended_annotations_in_spec(empty_fig, {}) is False
    assert sync_custom_arrows_in_handle(empty_fig, {}) is False
    assert sync_custom_arrows_in_spec(empty_fig, {}) is False

    bad_h = SimpleNamespace(layout_json=lambda: "{bad")
    bad_ax = SimpleNamespace(
        _handle=bad_h,
        _id=0,
        _blended_annotations=[{"owner_handle": bad_h}],
        _custom_arrows=[{"owner_handle": bad_h}],
    )
    bad_fig = SimpleNamespace(
        _handle=bad_h,
        _axes=[bad_ax],
        _blended_annotation_axes=[bad_ax],
        _custom_arrow_axes=[bad_ax],
    )
    assert sync_blended_annotations_in_spec(bad_fig, {}) is False
    assert sync_custom_arrows_in_handle(bad_fig, {}) is False
    assert sync_custom_arrows_in_spec(bad_fig, {}) is False
