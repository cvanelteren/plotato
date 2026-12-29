"""Wave 3 behavioral tests for widget.py, _widget_updates.py, _widget_events.py, and _widget_esm.py."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import plotato as plt
from plotato._widget_esm import (
    _extract_initial_control_values,
    _format_css_dim,
    render_widget_html,
)
from plotato.widget import (
    HeadlessPlotatoWidget,
    PlotatoWidget,
    _build_anywidget_class,
)


class _DummyTrait:
    def __init__(self, default: object = None) -> None:
        self._default = default

    def tag(self, **_kw: object) -> _DummyTrait:
        return self


class _FakeTraitlets:
    @staticmethod
    def Unicode(val: str = "") -> _DummyTrait:
        return _DummyTrait(val)

    @staticmethod
    def List(default_value: list | None = None) -> _DummyTrait:
        return _DummyTrait(list(default_value or []))

    @staticmethod
    def Dict(default_value: dict | None = None) -> _DummyTrait:
        return _DummyTrait(dict(default_value or {}))

    @staticmethod
    def Int(val: int = 0) -> _DummyTrait:
        return _DummyTrait(val)


class _FakeAnyWidgetBase:
    def __init__(self, **kwargs: object) -> None:
        self.html = kwargs.get("html", "")
        self.selected_points = kwargs.get("selected_points", [])
        self.selection_event = kwargs.get("selection_event", {})
        self.last_patch = kwargs.get("last_patch", {})
        self.patch_seq = kwargs.get("patch_seq", 0)
        self.xlim = kwargs.get("xlim", {})
        self.ylim = kwargs.get("ylim", {})
        self.camera_3d = kwargs.get("camera_3d", {})
        self.click_event = kwargs.get("click_event", {})
        self.control_values = kwargs.get("control_values", {})
        self.control_event = kwargs.get("control_event", {})
        self._control_cmd = kwargs.get("_control_cmd", {})
        self._event = kwargs.get("_event", {})
        self._observers: list[tuple[object, list[str]]] = []

    def observe(self, handler: object, names: list[str]) -> None:
        self._observers.append((handler, list(names)))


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


def test_widget_updates_events_esm_and_headless_protocol() -> None:
    """HeadlessPlotatoWidget exercises update options, JSON str patch_spec, sequenced events, and errors."""
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], label="Wave")
    fig.add_dropdown("mode", ["linear", "log"], selected="linear")
    fig.add_slider("gain", 0.0, 10.0, value=2.5)

    # _format_css_dim and static PNG render with height + width
    assert _format_css_dim("   ") is None
    static_html = render_widget_html(
        fig, width="400px", height="260px", interactive=False, dpi=72.0
    )
    assert "data:image/png;base64," in static_html and "height:260px" in static_html

    # _extract_initial_control_values with dropdown, None, broken interactive_spec, and malformed entries
    init_vals = _extract_initial_control_values(fig)
    assert init_vals["mode"] == "linear" and init_vals["gain"] == 2.5
    assert _extract_initial_control_values(None) == {}
    broken_fig = SimpleNamespace(
        interactive_spec=lambda: (_ for _ in ()).throw(RuntimeError("err"))
    )
    assert _extract_initial_control_values(broken_fig) == {}
    malformed_fig = SimpleNamespace(
        interactive_spec=lambda: {"controls": ["bad", {"kind": "slider"}]}
    )
    assert _extract_initial_control_values(malformed_fig) == {}

    # Unattached HeadlessPlotatoWidget error paths
    empty_w = HeadlessPlotatoWidget(None)
    empty_w._wire_figure_callbacks(None)
    with pytest.raises(RuntimeError, match="no attached Figure"):
        empty_w.patch_spec([])
    with pytest.raises(RuntimeError, match="no attached Figure"):
        empty_w.update_series(0, 0, y=[1.0, 2.0])
    with pytest.raises(TypeError, match="callable"):
        empty_w.on_click("not-callable")  # type: ignore[arg-type]

    # Attach figure via update() with all optional overrides
    empty_w.update(
        fig,
        width="500px",
        height="320px",
        dpi=96.0,
        interactive=True,
        linked_brush=True,
        facecolor="white",
    )
    assert "plotato-widget-frame" in empty_w.html_content

    # patch_spec with JSON string and invalid type
    empty_w.patch_spec(
        json.dumps([{"op": "replace", "path": "/suptitle", "value": "Patched"}])
    )
    assert empty_w.patch_seq == 1
    with pytest.raises(TypeError, match="JSON string or sequence"):
        empty_w.patch_spec(123)  # type: ignore[arg-type]

    # dispatch_event error on unknown event
    with pytest.raises(ValueError, match="Unknown widget event"):
        empty_w.dispatch_event("plotato:bogus", {})

    # Sequenced event dispatch covering empty/non-dict, select, click, camera3d, control
    seen: list[tuple[str, object]] = []
    empty_w.on_select(lambda pts: seen.append(("select", pts)))
    empty_w.on_click(lambda ev: seen.append(("click", ev)))
    empty_w.on_camera_change(lambda cam: seen.append(("camera", cam)))
    empty_w.on_control_change("gain", lambda val: seen.append(("control", val)))

    empty_w._dispatch_sequenced_event({})
    empty_w._dispatch_sequenced_event(
        {"view": "v1", "seq": 1, "type": "select", "detail": {"points": [{"i": 0}]}}
    )
    empty_w._dispatch_sequenced_event(
        {"view": "v1", "seq": 1, "type": "select", "detail": {"points": [{"i": 9}]}}
    )  # duplicate ignored
    empty_w._dispatch_sequenced_event(
        {"view": "v1", "seq": 2, "type": "click", "detail": {"x": 1.0, "y": 2.0}}
    )
    empty_w._dispatch_sequenced_event(
        {"view": "v1", "seq": 3, "type": "camera3d", "detail": {"0": {"elev": 25.0}}}
    )
    empty_w._dispatch_sequenced_event(
        {
            "view": "v1",
            "seq": 4,
            "type": "control",
            "detail": {"control_id": "gain", "value": 4.0},
        }
    )
    assert [k for k, _ in seen] == ["select", "click", "camera", "control"]


def test_build_anywidget_class_with_duck_typed_anywidget_and_traitlets() -> None:
    """_build_anywidget_class builds a working AnyWidget subclass without requiring real anywidget."""
    fake_aw_mod = SimpleNamespace(AnyWidget=_FakeAnyWidgetBase)
    live_cls = _build_anywidget_class(fake_aw_mod, _FakeTraitlets)

    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0], [1.0, 2.0])
    w = live_cls(fig, width="480px")
    assert w.HAS_ANYWIDGET is True
    assert "plotato-embed" in w.html

    events: list[str] = []
    w.on_select(lambda _p: events.append("select"))
    w.on_selection(lambda _e: events.append("selection"))
    w.on_zoom(lambda _z: events.append("zoom"))
    w.on_click(lambda _c: events.append("click"))
    w.on_camera_change(lambda _cam: events.append("camera"))
    w.on_control_change("k", lambda _v: events.append("control"))

    # set_state without super().set_state exercises fallback setattr + all dispatch branches
    w.set_state(
        {
            "selected_points": [{"index": 0}],
            "selection_event": {"mode": "box", "points": [{"index": 0}]},
            "xlim": {"0": [0.0, 1.0]},
            "click_event": {"x": 0.5, "y": 1.5},
            "camera_3d": {"0": {"elev": 30.0}},
            "control_event": {"control_id": "k", "value": 1.0},
        }
    )
    assert events == ["select", "selection", "zoom", "click", "camera", "control"]

    # When _resetting_state=True, set_state returns early without firing callbacks
    events.clear()
    w._resetting_state = True
    w.set_state({"click_event": {"x": 0.1}})
    w._resetting_state = False
    assert events == []

    # Direct trait observer callbacks
    w._on_event_change(
        {"new": {"view": "v2", "seq": 1, "type": "click", "detail": {"x": 0.2}}}
    )
    w._on_selection_event_change({"new": {"mode": "lasso", "points": []}})
    w._on_control_event_change({"new": {"control_id": "k", "value": 2.0}})
    assert events == ["click", "selection", "control"]

    # Fallback PlotatoWidget raises ImportError when anywidget is absent
    if not PlotatoWidget.HAS_ANYWIDGET:
        with pytest.raises(ImportError, match="anywidget"):
            PlotatoWidget(fig)
