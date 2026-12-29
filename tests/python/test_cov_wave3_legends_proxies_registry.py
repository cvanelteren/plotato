"""Wave 3 behavioral tests for legend proxies, registry, builders, and geo/size legends."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import plotato as plt
from plotato._legends_build import (
    _build_legend_entries,
    _handle_to_entry_dict,
)
from plotato._legends_entries import LegendEntry
from plotato._legends_proxies import (
    _LegendProxy,
    _LegendRef,
    _entry_to_mpl_handle,
    _legend_proxy_for,
    _legend_ref_for,
    _queued_slots_for,
)
from plotato._legends_registry import (
    _LegendTextProxy,
    _active_country_resolver,
    _apply_slot_text_colors,
    _effective_labelcolor,
    _forget_cleared_axes,
    _is_geometry_spec,
    _parse_labelcolor,
)
from plotato._legends_size_geo import geolegend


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


def test_legend_ref_and_proxy_lifecycle_queued_and_emitted() -> None:
    """_LegendRef and _LegendProxy handle queued slots, flush binding, removal, and stale references."""
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], color="#2563eb", label="Alpha")
    ax.plot([0.0, 1.0, 2.0], [2.0, 1.5, 2.5], color="#dc2626", label="Beta")

    # Queued outer legend on figure
    fig.legend(loc="r", title="Channels", queue=True)
    leg = _legend_proxy_for(fig)
    assert isinstance(leg, _LegendProxy)
    assert leg._ref is not None
    assert leg._ref.is_queued() is True
    assert leg._ref.is_alive() is True

    # Recolor queued entry and title before flush
    texts = leg.get_texts()
    assert [t.get_text() for t in texts] == ["Alpha", "Beta"]
    texts[0].set_color("#16a34a")
    leg.get_title().set_color("#7c3aed")

    # Exercise queued index error and labelcolor spec on queued ref
    with pytest.raises(IndexError, match="out of range"):
        leg._ref.set_text_color("#000000", item_index=99)
    assert leg._ref.set_entry_color(("eid", 999), "#000000") is False
    leg._ref.apply_labelcolor(None)
    leg._ref.apply_labelcolor(("single", "#111827"))
    leg._ref.apply_labelcolor(("seq", ["#2563eb", "#dc2626"]))

    # Flush queued legend via SVG render -> ref binds to emitted legend_id
    svg = fig.to_svg()
    assert "Alpha" in svg and "Beta" in svg and "Channels" in svg
    assert leg._ref.is_queued() is False
    assert leg._ref.legend_id is not None

    # Mutate entry via flushed token and via live proxy texts
    texts[1].set_color("#ea580c")
    assert leg._ref.set_entry_color(("tok", ("nonexistent", 999)), "#000000") is False

    # Inspect handles and forwarding
    assert len(leg.get_lines()) + len(leg.get_patches()) == 2
    assert leg._axes is fig._axes

    # Remove bound legend; second remove is a safe no-op
    leg.remove()
    assert leg._ref is None
    leg.remove()

    # Discovery finds surviving axes legend after figure legend removal
    ax.legend(loc="ul", title="Local")
    proxy2 = _legend_proxy_for(ax)
    assert proxy2 is not None
    assert proxy2.get_title().get_text() == "Local"
    assert len(proxy2.get_texts()) == 2


def test_legend_ref_defensive_paths_and_entry_to_mpl_handle() -> None:
    """_LegendRef and _entry_to_mpl_handle handle missing handles, broken bridges, and bad colors."""
    # Unbound ref returns False / None gracefully
    empty_ref = _LegendRef(SimpleNamespace(), legend_id=None)
    assert empty_ref.info() is None
    assert empty_ref.set_text_color("#111111") is False
    assert empty_ref.set_entry_color(("eid", 1), "#111111") is False
    assert empty_ref.texts() is None
    assert empty_ref.title() is None
    assert empty_ref.remove() is False

    # Broken bridge paths return None / False without crashing
    class _BrokenHandle:
        def legend_text_info(self, **_kw):
            raise RuntimeError("boom")

        def last_legend_id(self):
            raise RuntimeError("boom")

        def remove_legend(self, _lid):
            raise RuntimeError("boom")

        def legend_ids(self, **_kw):
            raise RuntimeError("boom")

    broken_owner = SimpleNamespace(_handle=_BrokenHandle(), _id=0)
    ref_last = _LegendRef.for_last_added(broken_owner, before_id=None)
    assert ref_last.legend_id is None
    broken_ref = _LegendRef(broken_owner, legend_id=42)
    assert broken_ref.info() is None
    assert broken_ref.remove() is False
    assert _legend_ref_for(broken_owner) is None
    assert _legend_ref_for(SimpleNamespace(_handle=None)) is None
    assert _queued_slots_for(SimpleNamespace(), None) == []

    # _LegendProxy without ref falls back to static texts and title
    static_proxy = _LegendProxy(
        SimpleNamespace(tag="target"),
        [
            LegendEntry(
                "BadColor", color="not_a_real_color", edgecolor="none", kind="patch"
            ),
            LegendEntry("Marker", color="#2563eb", kind="marker", marker="o"),
        ],
        ref=None,
        title="Static",
    )
    assert [t.get_text() for t in static_proxy.get_texts()] == ["BadColor", "Marker"]
    assert static_proxy.get_title().get_text() == "Static"
    assert static_proxy.tag == "target"
    assert len(static_proxy.get_patches()) == 1
    assert len(static_proxy.get_lines()) == 1

    # _entry_to_mpl_handle gracefully handles bad colors on patch and line entries
    h_patch = _entry_to_mpl_handle(
        LegendEntry(
            "P", color="invalid-color", edgecolor="none", kind="patch", hatch="//"
        )
    )
    assert h_patch.get_label() == "P"
    h_line = _entry_to_mpl_handle(
        LegendEntry("L", color="#059669", kind="line", linestyle="--")
    )
    assert h_line.get_label() == "L"


def test_legend_registry_and_build_helpers() -> None:
    """Legend registry helpers, text proxy, labelcolor parsing, and multi-row handle builders work."""
    tp = _LegendTextProxy("Init", color="#111111")
    tp.set_text("Updated")
    assert tp.get_text() == "Updated"
    assert repr(tp) == "_LegendTextProxy('Updated')"

    assert _parse_labelcolor("#2563eb") == ("single", "#2563eb")
    assert _parse_labelcolor(["#2563eb", "#dc2626"])[0] == "seq"
    assert _is_geometry_spec("polygon") is True
    assert _is_geometry_spec("country:NL") is True
    assert _is_geometry_spec(SimpleNamespace(geom_type="Polygon")) is True
    assert _is_geometry_spec(12345) is False

    # _effective_labelcolor with rc override
    with plt.rc.context({"legend.labelcolor": "#334155"}):
        spec = _effective_labelcolor(None)
        assert spec == ("single", "#334155")

    # _apply_slot_text_colors and _forget_cleared_axes no-ops
    _apply_slot_text_colors(SimpleNamespace(), {}, {})
    _forget_cleared_axes(None, [1, 2])

    # _handle_to_entry_dict and _build_legend_entries covering Mappable, Axes, multi-row, and mixed labels
    fig, ax = plt.subplots()
    m = ax.pcolormesh(np.arange(9, dtype=float).reshape(3, 3), cmap="viridis")
    m.label = "Field"
    d_map = _handle_to_entry_dict(m)
    assert d_map["kind"] == "patch" and d_map["label"] == "Field"
    assert _handle_to_entry_dict(()) == {"kind": "line"}

    ax.plot([0.0, 1.0], [0.0, 1.0], color="#dc2626", label="Curve")
    d_ax = _handle_to_entry_dict(ax)
    assert d_ax["label"] == "Curve"

    # Multi-row handles produce _LegendEntriesList with auto_center and multi_row_ncols
    l_a = ax.plot([0.0, 1.0], [0.0, 2.0], label="A")[0]
    l_b = ax.plot([0.0, 1.0], [1.0, 2.0], label="B")[0]
    multi = _build_legend_entries(
        handles=[[l_a, l_b], [l_a]], labels=["One", "Two", "Three"]
    )
    assert multi is not None and len(multi) == 3
    multi_h_only = _build_legend_entries(handles=[[l_a, l_b], [l_b, l_a]])
    assert multi_h_only is not None and len(multi_h_only) == 4

    # Handles-only with unlabeled tuple and primitive strings
    entries_h = _build_legend_entries(handles=[(l_a,), "PlainLabel"])
    assert entries_h is not None and len(entries_h) == 2
    assert entries_h[1]["label"] == "PlainLabel"

    # Labels-only with LegendEntry, dict, and artist handle
    entries_l = _build_legend_entries(
        labels=[
            LegendEntry("FromEntry", color="#111111"),
            {"label": "FromDict"},
            l_b,
            None,
        ]
    )
    assert entries_l is not None
    assert [e["label"] for e in entries_l] == ["FromEntry", "FromDict", "B"]


def test_geo_legend_geometry_specs_hatches_and_country_resolver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """geo_legend handles geometry spec lists, hatches, custom country resolver, and renders SVG."""
    # Patch country resolver to stay fast, deterministic, and offline
    resolved_codes: list[str] = []

    def _fake_country(code: str) -> object:
        resolved_codes.append(code)
        return SimpleNamespace(geom_type="Polygon")

    monkeypatch.setattr(
        plt.legend, "_resolve_country_geometry", _fake_country, raising=False
    )
    assert _active_country_resolver() is _fake_country

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.plot([0.0, 1.0], [0.0, 1.0])

    # 1. Sequence of geometry specs with string hatch and explicit labels
    leg1 = geolegend(
        ax,
        ["polygon", "country:NL", SimpleNamespace(geom_type="MultiPolygon")],
        labels=["Land", "Netherlands", "Islands"],
        colors=["#2563eb", "#16a34a", "#f59e0b"],
        hatches="//",
        title="Regions",
        loc="ur",
    )
    assert isinstance(leg1, _LegendProxy)
    assert resolved_codes == ["NL"]

    # 2. Dict of geometries with color overrides and empty hatch sequence
    leg2 = geolegend(
        ax,
        {"Water": "polygon", "Border": "line"},
        colors=["#0ea5e9", "#334155"],
        hatches=[],
        loc="ll",
    )
    assert isinstance(leg2, _LegendProxy)
    svg = fig.to_svg()
    assert "Regions" in svg and "Netherlands" in svg and "Water" in svg
