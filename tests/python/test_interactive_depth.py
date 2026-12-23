"""Wave 3A tests: Atomic RFC 6902 JSON Patch, fast series updates, linked brushing/lasso,
and interactive HTML5 animation frame scrubber."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
import types
from pathlib import Path

import numpy as np
import plotato as plt
import pytest
from plotato import Animation, FuncAnimation, PlotatoWidget
from plotato.animation import animation_runtime_js, animation_script_tag
from plotato.widget import HeadlessPlotatoWidget, _build_anywidget_class

REPO_ROOT = Path(__file__).resolve().parents[2]
EMBED_JS_PATH = REPO_ROOT / "crates" / "plotato-wasm" / "src" / "embed.js"


def _extract_payload(html: str) -> dict:
    m = re.search(
        r'<script\s+type="application/json"[^>]*>(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    assert m is not None, "Missing embedded JSON payload"
    return json.loads(m.group(1))


def _chromium_executable() -> str | None:
    for name in ("chromium", "chromium-browser", "google-chrome"):
        path = shutil.which(name)
        if path:
            return path
    return None


def _launch_chromium(pw):
    exe = _chromium_executable()
    if exe:
        return pw.chromium.launch(headless=True, executable_path=exe)
    return pw.chromium.launch(headless=True)


# ---------------------------------------------------------------------------
# 1. Atomic RFC 6902 JSON Patch & Fast Series Updates
# ---------------------------------------------------------------------------


def test_apply_patch_all_rfc6902_ops_escaping_and_live_handles() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0))
    ax0, ax1 = axs[0], axs[1]
    ax0.plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], label="Wave")
    ax0.format(title="Initial A", xlabel="Time ($t$)", ylabel="Signal ($y$)")
    twin = ax0.twinx()
    twin.plot([0.0, 1.0, 2.0], [10.0, 20.0, 30.0], color="#d62728", label="Twin")
    ax1.scatter([0.0, 1.0], [0.5, 1.5], label="Pts")

    # Apply add, remove, replace, move, copy, test, '-' append, and ~0/~1 pointer escaping
    # (escape test on custom_colormaps keys containing '/' and '~')
    ret = fig.apply_patch(
        [
            {"op": "test", "path": "/schema_version", "value": 1},
            {"op": "replace", "path": "/axes/0/config/title", "value": "Patched A"},
            {"op": "add", "path": "/suptitle", "value": "Wave 3A Suptitle"},
            {"op": "add", "path": "/axes/0/series/0/Line/x/-", "value": 3.0},
            {"op": "add", "path": "/axes/0/series/0/Line/y/-", "value": 2.5},
            {
                "op": "copy",
                "from": "/axes/0/config/title",
                "path": "/axes/1/config/title",
            },
            {
                "op": "add",
                "path": "/custom_colormaps/a~1b~0c",
                "value": [[0, 0, 0, 255], [255, 255, 255, 255]],
            },
            {
                "op": "test",
                "path": "/custom_colormaps/a~1b~0c/1/0",
                "value": 255.0,
            },
            {
                "op": "move",
                "from": "/custom_colormaps/a~1b~0c",
                "path": "/custom_colormaps/moved~1lut",
            },
            {"op": "remove", "path": "/custom_colormaps/moved~1lut"},
        ]
    )
    assert ret is fig

    spec = json.loads(fig.to_json())
    assert spec["suptitle"] == "Wave 3A Suptitle"
    assert spec["axes"][0]["config"]["title"] == "Patched A"
    assert spec["axes"][1]["config"]["title"] == "Patched A"
    assert spec["axes"][0]["series"][0]["Line"]["x"] == [0.0, 1.0, 2.0, 3.0]
    assert spec["axes"][0]["series"][0]["Line"]["y"] == [1.0, 2.0, 1.5, 2.5]
    assert spec["custom_colormaps"] == {}

    # Live Axes and twin handles MUST stay attached after apply_patch!
    ax0.format(ylabel="Still Live ($y$)")
    twin.format(ylabel="Twin Still Live ($z$)")
    svg = fig.to_svg()
    assert "Patched A" in svg
    assert "Still Live" in svg
    assert "Twin Still Live" in svg


def test_apply_patch_atomic_rollback_on_errors_and_validation() -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], label="Signal")
    ax.format(title="Original")
    before_json = fig.to_json()

    # 1. Mid-patch test failure
    with pytest.raises(ValueError, match="test"):
        fig.apply_patch(
            [
                {"op": "replace", "path": "/suptitle", "value": "Dirty"},
                {"op": "test", "path": "/axes/0/config/title", "value": "Wrong"},
            ]
        )
    assert fig.to_json() == before_json

    # 2. Bad schema_version rejected post-patch
    with pytest.raises(ValueError):
        fig.apply_patch(
            [
                {"op": "replace", "path": "/suptitle", "value": "Dirty"},
                {"op": "replace", "path": "/schema_version", "value": 99},
            ]
        )
    assert fig.to_json() == before_json

    # 3. Invalid scale rejected post-patch
    with pytest.raises(ValueError):
        fig.apply_patch(
            [
                {"op": "replace", "path": "/suptitle", "value": "Dirty"},
                {
                    "op": "replace",
                    "path": "/axes/0/config/xscale",
                    "value": "BogusScale",
                },
            ]
        )
    assert fig.to_json() == before_json

    # 4. Invalid DPI rejected by FigureSpec::validate()
    with pytest.raises(ValueError):
        fig.apply_patch(
            [
                {"op": "replace", "path": "/suptitle", "value": "Dirty"},
                {"op": "replace", "path": "/dpi", "value": -10.0},
            ]
        )
    assert fig.to_json() == before_json

    # 5. Mismatched Line x/y lengths rejected by validate()
    with pytest.raises(ValueError):
        fig.apply_patch(
            [
                {"op": "add", "path": "/axes/0/series/0/Line/x/-", "value": 9.0},
            ]
        )
    assert fig.to_json() == before_json

    # 6. Strict RFC 6901 index validation (leading zero, '-', negative)
    for bad_ptr in ("/axes/01", "/axes/-", "/axes/-1"):
        with pytest.raises(ValueError):
            fig.apply_patch([{"op": "remove", "path": bad_ptr}])
    assert fig.to_json() == before_json

    # 7. JSON string input also works
    fig.apply_patch(
        '[{"op": "replace", "path": "/axes/0/config/title", "value": "StrOK"}]'
    )
    assert json.loads(fig.to_json())["axes"][0]["config"]["title"] == "StrOK"


def test_update_series_fast_path_and_60fps_benchmark() -> None:
    n = 256
    x = np.linspace(0.0, 2.0 * np.pi, n)
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(x, np.sin(x), color="#2b5b84", label="Wave")
    ax.format(xlim=(0.0, 2.0 * np.pi), ylim=(-1.2, 1.2), title="Live 60 FPS")

    # Mismatched length raises atomically without corrupting series
    with pytest.raises(ValueError, match="mismatched"):
        fig.update_series(0, 0, y=np.zeros(n - 1))
    assert len(json.loads(fig.to_json())["axes"][0]["series"][0]["Line"]["y"]) == n

    # Out-of-range series index raises IndexError
    with pytest.raises(IndexError):
        fig.update_series(0, 5, y=np.zeros(n))

    # Measure 60 sequential slider updates (data mutation + SVG render)
    n_frames = 60
    t0 = time.perf_counter()
    for frame in range(n_frames):
        phase = 0.1 * frame
        fig.update_series(0, 0, y=np.sin(x + phase))
        svg = fig.to_svg()
        assert "<svg" in svg
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_frame = elapsed_ms / n_frames
    # Fast Rust path should easily clear 60 FPS budget (< 16.7 ms/frame; allow generous CI margin)
    assert ms_per_frame < 25.0, (
        f"update_series + SVG too slow: {ms_per_frame:.2f} ms/frame"
    )

    # Also verify pure update_series data mutation latency is sub-millisecond
    t1 = time.perf_counter()
    for frame in range(200):
        fig.update_series(ax, 0, y=np.cos(x + 0.05 * frame))
    data_ms = ((time.perf_counter() - t1) * 1000.0) / 200.0
    assert data_ms < 2.0, f"update_series data-only too slow: {data_ms:.3f} ms/call"

    # Verify Scatter & Bar update_series too
    fig2, axs2 = plt.subplots(1, 2, figsize=(6.0, 3.0))
    axs2[0].scatter([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
    axs2[1].bar([0.0, 1.0, 2.0], [2.0, 4.0, 1.0])
    fig2.update_series(0, 0, x=[0.5, 1.5, 2.5], y=[3.0, 1.0, 2.0])
    fig2.update_series(1, 0, y=[5.0, 3.0, 6.0])
    s2 = json.loads(fig2.to_json())
    assert s2["axes"][0]["series"][0]["Scatter"]["x"] == [0.5, 1.5, 2.5]
    assert s2["axes"][1]["series"][0]["Bar"]["heights"] == [5.0, 3.0, 6.0]


def test_widget_patch_spec_update_series_and_on_selection_dedup(tmp_path: Path) -> None:
    import traitlets

    fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0))
    axs[0].scatter([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0], label="A")
    axs[1].scatter([3.0, 2.0, 1.0, 0.0], [4.0, 3.0, 2.0, 1.0], label="B")
    axs[0].format(title="Panel A")
    axs[1].format(title="Panel B")

    # 1. Headless widget patch_spec & update_series & on_selection
    hw = HeadlessPlotatoWidget(fig, linked_brush=True)
    assert "Panel A" in hw.html_content
    assert hw.patch_seq == 0
    assert _extract_payload(hw.html)["linked_brush"] is True

    selections: list[dict] = []
    selects: list[list] = []
    hw.on_selection(selections.append)
    hw.on_select(selects.append)

    # Incremental patch_spec updates HTML, increments monotonic patch_seq, preserves state
    hw.patch_spec(
        [{"op": "replace", "path": "/axes/0/config/title", "value": "Panel A Patched"}]
    )
    assert hw.patch_seq == 1
    assert hw.last_patch["seq"] == 1
    assert hw.last_patch["kind"] == "patch"
    assert "Panel A Patched" in hw.html_content

    # Atomic failure on patch_spec leaves widget HTML & patch_seq untouched
    prev_html = hw.html_content
    with pytest.raises(ValueError):
        hw.patch_spec([{"op": "replace", "path": "/schema_version", "value": 99}])
    assert hw.patch_seq == 1
    assert hw.html_content == prev_html

    # Fast update_series increments patch_seq and refreshes HTML
    hw.update_series(0, 0, y=[10.0, 20.0, 30.0, 40.0])
    assert hw.patch_seq == 2
    assert hw.last_patch["seq"] == 2
    assert hw.last_patch["kind"] == "series"
    assert _extract_payload(hw.html)["axes"][0]["series_2d"][0]["points"][0][1] == 10.0

    # Rich plotato:selection dispatch
    hw.dispatch_event(
        "plotato:selection",
        {
            "mode": "lasso",
            "axes_index": 0,
            "indices": [1, 2],
            "linked_axes": [0, 1],
            "x_range": [0.8, 2.2],
            "y_range": [15.0, 35.0],
            "polygon": [[0.8, 15.0], [2.2, 15.0], [2.2, 35.0], [0.8, 35.0]],
            "points": [
                {"axes_id": 0, "series_idx": 0, "point_idx": 1, "x": 1.0, "y": 20.0}
            ],
        },
    )
    assert len(selections) == 1
    assert selections[0]["mode"] == "lasso"
    assert selections[0]["indices"] == [1, 2]
    assert selections[0]["linked_axes"] == [0, 1]
    assert len(selects) == 1

    # 2. Mocked live AnyWidget: view-ID dedup + zero listener leaks on remount in Node
    class _FakeBase(traitlets.HasTraits):
        def set_state(self, sync_data: dict) -> None:
            for k, v in sync_data.items():
                if self.has_trait(k):
                    setattr(self, k, v)

    LiveCls = _build_anywidget_class(
        types.SimpleNamespace(AnyWidget=_FakeBase), traitlets
    )
    lw = LiveCls(fig, linked_brush=True)
    sel_events: list[dict] = []
    lw.on_selection(sel_events.append)

    ev_detail = {
        "mode": "lasso",
        "axes_index": 0,
        "indices": [0, 1],
        "linked_axes": [0, 1],
        "points": [{"point_idx": 0}, {"point_idx": 1}],
        "x_range": [0.0, 1.0],
        "y_range": [1.0, 2.0],
        "polygon": [[0.0, 1.0], [1.0, 1.0], [1.0, 2.0]],
    }
    # Alternating views fire cleanly; exact duplicate (view, seq) is deduplicated
    lw.set_state(
        {
            "selected_points": ev_detail["points"],
            "selection_event": ev_detail,
            "_event": {
                "view": "pv1",
                "seq": 1,
                "type": "selection",
                "detail": ev_detail,
            },
        }
    )
    lw.set_state(
        {
            "selected_points": ev_detail["points"],
            "selection_event": ev_detail,
            "_event": {
                "view": "pv1",
                "seq": 1,
                "type": "selection",
                "detail": ev_detail,
            },
        }
    )
    lw.set_state(
        {
            "selected_points": ev_detail["points"],
            "selection_event": ev_detail,
            "_event": {
                "view": "pv2",
                "seq": 1,
                "type": "selection",
                "detail": ev_detail,
            },
        }
    )
    assert len(sel_events) == 2

    # Node ESM syntax + container persistence + zero listener leak check
    if shutil.which("node") is not None:
        check = subprocess.run(
            ["node", "--input-type=module", "--check"],
            input=PlotatoWidget._esm,
            text=True,
            capture_output=True,
            check=False,
        )
        assert check.returncode == 0, f"ESM syntax error: {check.stderr}"

        esm_file = tmp_path / "widget_wave3a.mjs"
        esm_file.write_text(lw._esm, encoding="utf-8")
        runner = f"""
import {{ render }} from {json.dumps(esm_file.as_uri())};
function makeEl() {{
  const listeners = new Map();
  return {{
    children: [],
    innerHTML: "",
    className: "",
    appendChild(c) {{ this.children.push(c); return c; }},
    querySelectorAll() {{ return []; }},
    addEventListener(t, fn) {{
      if (!listeners.has(t)) listeners.set(t, []);
      listeners.get(t).push(fn);
    }},
    removeEventListener(t, fn) {{
      const a = listeners.get(t);
      if (a) listeners.set(t, a.filter(x => x !== fn));
    }},
    listenerCount() {{
      let total = 0;
      for (const arr of listeners.values()) total += arr.length;
      return total;
    }},
    dispatch(t, detail) {{
      for (const fn of (listeners.get(t) || [])) fn({{ detail }});
    }},
  }};
}}
globalThis.document = {{ createElement: () => makeEl() }};
globalThis.window = {{}};
const emitted = [];
const handlers = new Map();
const state = {{ html: "", last_patch: {{}} }};
const model = {{
  get: (k) => state[k],
  set: (k, v) => {{ state[k] = v; }},
  save_changes: () => {{ emitted.push(state._event); }},
  on: (e, fn) => {{ handlers.set(e, fn); }},
  off: (e, fn) => {{ if (handlers.get(e) === fn) handlers.delete(e); }},
}};
const host = makeEl();
const cleanup = render({{ model, el: host }});
const containerBefore = host.children[0];
// Apply 3 incremental patches: DOM container stays identical & listeners never multiply
for (let s = 1; s <= 3; s++) {{
  state.last_patch = {{ seq: s, kind: "patch" }};
  state.html = "<div>patch-" + s + "</div>";
  handlers.get("change:html")();
}}
const sameContainer = host.children[0] === containerBefore;
const listenersWhileMounted = containerBefore.listenerCount();
// Dispatch paired plotato:selection + plotato:select(_from_selection=true): must emit ONCE!
containerBefore.dispatch("plotato:selection", {{ mode: "lasso", indices: [0, 2], points: [] }});
containerBefore.dispatch("plotato:select", {{ mode: "lasso", indices: [0, 2], points: [], _from_selection: true }});
cleanup();
const listenersAfterUnmount = containerBefore.listenerCount();
console.log(JSON.stringify({{ sameContainer, listenersWhileMounted, listenersAfterUnmount, emittedCount: emitted.length, emittedType: emitted[0] && emitted[0].type }}));
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", runner],
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        assert res["sameContainer"] is True
        assert res["listenersWhileMounted"] == 5
        assert res["listenersAfterUnmount"] == 0
        assert res["emittedCount"] == 1
        assert res["emittedType"] == "selection"


# ---------------------------------------------------------------------------
# 2. Interactive Linked Brushing & Lasso Cross-Panel Selection
# ---------------------------------------------------------------------------


def test_linked_brush_embed_metadata_js_syntax_and_static_svg_unchanged() -> None:
    rng = np.random.default_rng(7)
    x = np.concatenate([rng.normal(1.0, 0.25, 10), rng.normal(5.0, 0.25, 10)])
    y1 = np.concatenate([rng.normal(1.0, 0.25, 10), rng.normal(5.0, 0.25, 10)])
    y2 = np.concatenate([rng.normal(5.0, 0.25, 10), rng.normal(1.0, 0.25, 10)])

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2))
    axs[0].scatter(x, y1, color="#2b5b84", label="Cluster View A")
    axs[1].scatter(x, y2, color="#d95f02", label="Cluster View B")
    axs[0].format(title="Panel A", xlabel="Feature X ($x$)", ylabel="Metric 1 ($y_1$)")
    axs[1].format(title="Panel B", xlabel="Feature X ($x$)", ylabel="Metric 2 ($y_2$)")

    # Static SVG stays completely clean (no lasso/brush classes)
    static_svg = fig.to_svg()
    assert "plotato-lasso" not in static_svg
    assert "plotato-brush" not in static_svg

    html = fig.to_embed_html(linked_brush=True)
    payload = _extract_payload(html)
    assert payload["linked_brush"] is True
    assert 'data-mp-action="lasso"' in html
    assert 'data-mp-action="box-select"' in html
    assert 'data-mp-action="linked-brush" aria-pressed="true"' in html
    assert 'data-mp-action="clear-selection"' in html

    if shutil.which("node") is not None:
        check = subprocess.run(
            ["node", "--check", str(EMBED_JS_PATH)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, f"embed.js syntax error: {check.stderr}"
        check_rt = subprocess.run(
            ["node", "--check"],
            input=plt.embed_html_runtime_js(),
            text=True,
            capture_output=True,
            check=False,
        )
        assert check_rt.returncode == 0, f"runtime JS syntax error: {check_rt.stderr}"


def test_linked_brush_lasso_and_clear_in_headless_chromium(tmp_path: Path) -> None:
    pw_mod = pytest.importorskip("playwright.sync_api")

    # Two clearly separated clusters of 6 points each (indices 0..5 at bottom-left, 6..11 at top-right)
    x = np.array([0.8, 1.0, 1.2, 0.9, 1.1, 1.0, 7.8, 8.0, 8.2, 7.9, 8.1, 8.0])
    y1 = np.array([1.0, 1.2, 0.9, 1.1, 0.8, 1.0, 8.0, 8.2, 7.9, 8.1, 7.8, 8.0])
    y2 = np.array([8.0, 7.8, 8.1, 7.9, 8.2, 8.0, 1.0, 0.8, 1.1, 0.9, 1.2, 1.0])

    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.6))
    axs[0].scatter(x, y1, color="#2b5b84", s=36.0, label="View A")
    axs[1].scatter(x, y2, color="#d95f02", s=36.0, label="View B")
    axs[0].format(xlim=(0.0, 9.0), ylim=(0.0, 9.0), title="View A")
    axs[1].format(xlim=(0.0, 9.0), ylim=(0.0, 9.0), title="View B")

    embed = fig.to_embed_html(linked_brush=True)
    page_html = f"""<!doctype html>
<html><head><meta charset="utf-8"></head>
<body style="margin:20px;">
{embed}
<script>
window.__selectionEvents = [];
document.addEventListener("plotato:selection", function(ev) {{
  window.__selectionEvents.push(ev.detail);
}});
</script>
</body></html>"""
    html_file = tmp_path / "linked_brush.html"
    html_file.write_text(page_html, encoding="utf-8")

    with pw_mod.sync_playwright() as pw:
        browser = _launch_chromium(pw)
        try:
            page = browser.new_page(viewport={"width": 1000, "height": 700})
            page.goto(html_file.as_uri(), wait_until="load")

            # Click Lasso tool button
            lasso_btn = page.locator('[data-mp-action="lasso"]')
            lasso_btn.click()
            assert lasso_btn.get_attribute("aria-pressed") == "true"

            # Compute exact client coordinates around cluster 0 (x in [0.2, 2.5], y in [0.2, 2.5]) in axes 0
            poly_client = page.evaluate(
                """() => {
                const root = document.querySelector('.plotato-embed');
                const dataEl = root.querySelector('script[type="application/json"]');
                const meta = JSON.parse(dataEl.textContent);
                const ax0 = meta.axes[0];
                const pb = ax0.plot_box;
                const svg = root.querySelector('svg[data-mp-svg="1"]');
                const rect = svg.getBoundingClientRect();
                const sx = rect.width / meta.figure_width_pt;
                const sy = rect.height / meta.figure_height_pt;
                function dataToClient(dx, dy) {
                  const tx = (dx - ax0.x_bounds[0]) / (ax0.x_bounds[1] - ax0.x_bounds[0]);
                  const ty = (dy - ax0.y_bounds[0]) / (ax0.y_bounds[1] - ax0.y_bounds[0]);
                  const svgX = pb.x + tx * pb.width;
                  const svgY = pb.y + (1 - ty) * pb.height;
                  return [rect.left + svgX * sx, rect.top + svgY * sy];
                }
                return [
                  dataToClient(0.2, 0.2),
                  dataToClient(2.5, 0.2),
                  dataToClient(2.5, 2.5),
                  dataToClient(0.2, 2.5),
                  dataToClient(0.2, 0.2),
                ];
            }"""
            )

            # Perform real freehand pointer drag drawing lasso polygon
            page.mouse.move(poly_client[0][0], poly_client[0][1])
            page.mouse.down()
            for pt in poly_client[1:]:
                page.mouse.move(pt[0], pt[1], steps=4)
            page.mouse.up()

            # Verify lasso polygon element, rich plotato:selection event, and cross-panel highlights + dimming
            state = page.evaluate(
                """() => {
                const svg = document.querySelector('svg[data-mp-svg="1"]');
                const lassoPoly = svg.querySelector('polygon.plotato-lasso');
                const dimmed = Array.from(svg.querySelectorAll('[data-mp-brush-dimmed="1"]')).map(el => ({
                  ax: Number(el.getAttribute('data-mp-series-ax')),
                  opacity: parseFloat(getComputedStyle(el).opacity),
                }));
                const hiAx0 = Array.from(svg.querySelectorAll('[data-mp-brush-ax="0"]')).map(el => Number(el.getAttribute('data-mp-point-idx'))).sort((a,b)=>a-b);
                const hiAx1 = Array.from(svg.querySelectorAll('[data-mp-brush-ax="1"]')).map(el => Number(el.getAttribute('data-mp-point-idx'))).sort((a,b)=>a-b);
                return {
                  hasLassoPoly: !!lassoPoly,
                  dimmed,
                  hiAx0,
                  hiAx1,
                  events: window.__selectionEvents,
                };
            }"""
            )

            assert state["hasLassoPoly"] is True
            assert state["hiAx0"] == [0, 1, 2, 3, 4, 5]
            assert state["hiAx1"] == [0, 1, 2, 3, 4, 5]
            assert sorted(d["ax"] for d in state["dimmed"]) == [0, 1]
            for d in state["dimmed"]:
                assert d["opacity"] == pytest.approx(0.2, abs=0.05)

            assert len(state["events"]) >= 1
            ev = state["events"][-1]
            assert ev["mode"] == "lasso"
            assert ev["axes_index"] == 0
            assert ev["indices"] == [0, 1, 2, 3, 4, 5]
            assert sorted(ev["linked_axes"]) == [0, 1]
            assert len(ev["polygon"]) >= 4
            assert len(ev["x_range"]) == 2 and len(ev["y_range"]) == 2

            # Press Escape -> clears selection, restores full opacity, emits mode="clear"
            page.keyboard.press("Escape")
            cleared = page.evaluate(
                """() => {
                const svg = document.querySelector('svg[data-mp-svg="1"]');
                return {
                  lassoCount: svg.querySelectorAll('polygon.plotato-lasso').length,
                  dimmedCount: svg.querySelectorAll('[data-mp-brush-dimmed="1"]').length,
                  highlightCount: svg.querySelectorAll('.plotato-brush-point').length,
                  lastEvent: window.__selectionEvents[window.__selectionEvents.length - 1],
                };
            }"""
            )
            assert cleared["lassoCount"] == 0
            assert cleared["dimmedCount"] == 0
            assert cleared["highlightCount"] == 0
            assert cleared["lastEvent"]["mode"] == "clear"
            assert cleared["lastEvent"]["indices"] == []

            # Also test Box-Select mode + double-click clear!
            page.locator('[data-mp-action="box-select"]').click()
            page.mouse.move(poly_client[0][0], poly_client[0][1])
            page.mouse.down()
            page.mouse.move(poly_client[2][0], poly_client[2][1], steps=4)
            page.mouse.up()

            box_ev = page.evaluate(
                "() => window.__selectionEvents[window.__selectionEvents.length - 1]"
            )
            assert box_ev["mode"] == "box"
            assert box_ev["indices"] == [0, 1, 2, 3, 4, 5]
            assert sorted(box_ev["linked_axes"]) == [0, 1]

            # Double-click on panel clears selection
            cx = 0.5 * (poly_client[0][0] + poly_client[2][0])
            cy = 0.5 * (poly_client[0][1] + poly_client[2][1])
            page.mouse.dblclick(cx, cy)
            after_dbl = page.evaluate(
                """() => ({
                dimmedCount: document.querySelectorAll('[data-mp-brush-dimmed="1"]').length,
                lastMode: window.__selectionEvents[window.__selectionEvents.length - 1].mode,
            })"""
            )
            assert after_dbl["dimmedCount"] == 0
            assert after_dbl["lastMode"] == "clear"
        finally:
            browser.close()


# ---------------------------------------------------------------------------
# 3. Interactive Animation / Frame Scrubber
# ---------------------------------------------------------------------------


def test_animation_to_embed_html_svg_png_shared_runtime_and_unique_ids() -> None:
    x = np.linspace(0.0, 2.0 * np.pi, 40)
    figs = []
    for k in range(5):
        f, ax = plt.subplots(figsize=(3.2, 2.2))
        ax.plot(x, np.sin(x + 0.5 * k), color="#2b5b84")
        ax.format(xlim=(0.0, 2.0 * np.pi), ylim=(-1.2, 1.2), title=f"Frame #{k + 1}")
        figs.append(f)

    anim = Animation(figs, fps=10.0, dpi=80.0)

    # 1. Default format for native Figures is crisp vector SVG
    svg_embed = anim.to_embed_html(fps=10.0, loop="reflect", autoplay=False)
    assert 'data-mp-anim-format="svg"' in svg_embed
    assert 'data-mp-anim-slider="1"' in svg_embed
    assert 'data-mp-anim-action="play"' in svg_embed
    assert 'data-mp-anim-action="prev"' in svg_embed
    assert 'data-mp-anim-action="next"' in svg_embed
    assert 'data-mp-anim-action="loop-mode" data-mp-loop-mode="reflect"' in svg_embed
    assert 'data-mp-anim-speed="1"' in svg_embed
    assert "Frame 1 / 5" in svg_embed
    assert "<svg " in svg_embed
    # Zero external CDN links
    no_ns = (
        svg_embed.lower()
        .replace('xmlns="http://www.w3.org/2000/svg"', "")
        .replace('xmlns=\\"http://www.w3.org/2000/svg\\"', "")
    )
    assert "http://" not in no_ns and "https://" not in no_ns

    # 2. Explicit PNG format & raster numpy frames
    png_embed = anim.to_embed_html(
        format="png", dpi=72, show_speed=False, show_frame_counter=False
    )
    assert 'data-mp-anim-format="png"' in png_embed
    assert "data:image/png;base64," in png_embed
    assert '<select class="mp-anim-speed"' not in png_embed
    assert '<span class="mp-anim-counter"' not in png_embed

    rgba_frames = [
        np.full((16, 20, 4), [40 * i, 120, 200, 255], dtype=np.uint8) for i in range(4)
    ]
    anim_px = Animation(rgba_frames, fps=8.0)
    px_embed = anim_px.to_embed_html()
    assert 'data-mp-anim-format="png"' in px_embed
    assert "data:image/png;base64," in px_embed

    # 3. include_js=False + shared animation_runtime_js() + zero ID collisions across 2 players
    p1 = anim.to_embed_html(include_js=False)
    p2 = anim.to_embed_html(include_js=False)
    assert "window.__plotatoAnimQueue" in p1
    assert "window.__plotatoAnimQueue" in p2
    assert "function advanceTick()" not in p1
    rt = animation_runtime_js()
    assert "window.__plotatoInitAnimation" in rt
    assert "<script>" in animation_script_tag()

    combined = p1 + "\n" + p2
    all_ids = re.findall(r'\bid="([^"]+)"', combined)
    assert len(all_ids) >= 4
    assert len(all_ids) == len(set(all_ids)), (
        f"Duplicate IDs across dual animation players: {all_ids}"
    )

    # 4. to_jshtml & to_widget
    jshtml = anim.to_jshtml(fps=12.0)
    assert 'data-mp-anim-slider="1"' in jshtml
    widget = anim.to_widget(fps=12.0)
    assert 'data-mp-anim-slider="1"' in widget._repr_html_()
    assert widget.html_content == widget.html

    # 5. node --check on animation runtime JS
    if shutil.which("node") is not None:
        chk = subprocess.run(
            ["node", "--check"],
            input=rt,
            text=True,
            capture_output=True,
            check=False,
        )
        assert chk.returncode == 0, f"animation_runtime_js syntax error: {chk.stderr}"


def test_animation_scrubber_interactive_in_headless_chromium(tmp_path: Path) -> None:
    pw_mod = pytest.importorskip("playwright.sync_api")

    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    x = np.linspace(0.0, 2.0 * np.pi, 32)

    def _update(i: int) -> None:
        ax.clear()
        ax.plot(x, np.sin(x + 0.6 * i), color="#2b5b84")
        ax.format(xlim=(0.0, 2.0 * np.pi), ylim=(-1.2, 1.2), title=f"Step-{i}")

    anim = FuncAnimation(fig, _update, frames=5, fps=10.0)
    player1 = anim.to_embed_html(
        include_js=False, fps=10.0, loop="loop", autoplay=False
    )
    player2 = anim.to_embed_html(include_js=False, fps=5.0, loop="once", autoplay=False)

    doc_html = f"""<!doctype html>
<html><head><meta charset="utf-8">{animation_script_tag()}</head>
<body style="margin:20px;">
{player1}
{player2}
</body></html>"""
    html_file = tmp_path / "anim_scrubber.html"
    html_file.write_text(doc_html, encoding="utf-8")

    with pw_mod.sync_playwright() as pw:
        browser = _launch_chromium(pw)
        try:
            page = browser.new_page(viewport={"width": 1000, "height": 800})
            page.goto(html_file.as_uri(), wait_until="load")

            roots = page.locator('[data-mp-anim-root="1"]')
            assert roots.count() == 2

            r0 = roots.nth(0)
            r1 = roots.nth(1)

            # Verify initial state
            assert r0.get_attribute("data-mp-current-frame") == "0"
            assert (
                "Frame 1 / 5 · 0.00s"
                in r0.locator('[data-mp-anim-counter="1"]').inner_text()
            )
            assert "Step-0" in r0.locator('[data-mp-anim-stage="1"]').inner_text()

            # Step forward button -> frame 1 (0.10s)
            r0.locator('[data-mp-anim-action="next"]').click()
            assert r0.get_attribute("data-mp-current-frame") == "1"
            assert (
                "Frame 2 / 5 · 0.10s"
                in r0.locator('[data-mp-anim-counter="1"]').inner_text()
            )
            assert "Step-1" in r0.locator('[data-mp-anim-stage="1"]').inner_text()
            # Player 2 remains completely independent at frame 0!
            assert r1.get_attribute("data-mp-current-frame") == "0"

            # Scrubber slider jump -> frame 3 (0.30s)
            r0.locator('[data-mp-anim-slider="1"]').evaluate(
                """(el) => { el.value = "3"; el.dispatchEvent(new Event("input", { bubbles: true })); }"""
            )
            assert r0.get_attribute("data-mp-current-frame") == "3"
            assert (
                "Frame 4 / 5 · 0.30s"
                in r0.locator('[data-mp-anim-counter="1"]').inner_text()
            )
            assert "Step-3" in r0.locator('[data-mp-anim-stage="1"]').inner_text()

            # Step back button -> frame 2
            r0.locator('[data-mp-anim-action="prev"]').click()
            assert r0.get_attribute("data-mp-current-frame") == "2"

            # Focused keyboard shortcuts: End -> 4, Home -> 0, ArrowRight -> 1
            r0.focus()
            page.keyboard.press("End")
            assert r0.get_attribute("data-mp-current-frame") == "4"
            page.keyboard.press("Home")
            assert r0.get_attribute("data-mp-current-frame") == "0"
            page.keyboard.press("ArrowRight")
            assert r0.get_attribute("data-mp-current-frame") == "1"

            # Loop mode toggle cycles Loop -> Once -> Reflect
            loop_btn = r0.locator('[data-mp-anim-action="loop-mode"]')
            assert loop_btn.get_attribute("data-mp-loop-mode") == "loop"
            loop_btn.click()
            assert loop_btn.get_attribute("data-mp-loop-mode") == "once"
            loop_btn.click()
            assert loop_btn.get_attribute("data-mp-loop-mode") == "reflect"

            # Speed selector 4x + Play -> advances frames cleanly
            r0.locator('[data-mp-anim-speed="1"]').select_option("4")
            play_btn = r0.locator('[data-mp-anim-action="play"]')
            play_btn.click()
            assert play_btn.get_attribute("aria-pressed") == "true"
            page.wait_for_timeout(160)
            play_btn.click()
            assert play_btn.get_attribute("aria-pressed") == "false"
        finally:
            browser.close()


# ---------------------------------------------------------------------------
# 4. QA Regression Suite (P1 blockers & edge cases)
# ---------------------------------------------------------------------------


def test_qa_regressions_atomic_queue_errorbar_nonfinite_log_and_ownership() -> None:
    # 1. Rejected patch must NOT flush _guide_queue or mutate live _handle
    f, a = plt.subplots()
    a.plot([0, 1], [1, 2], label="Signal")
    a.legend(queue=True)
    before = f._handle.to_json()
    for bad_op in (
        {"op": "remove", "path": "/missing"},
        {"op": "replace", "path": "/schema_version", "value": 2},
    ):
        with pytest.raises(ValueError):
            f.apply_patch([bad_op])
        assert len(f._guide_queue) == 1
        assert f._handle.to_json() == before

    # 2. ErrorBar length mismatch rejected atomically on update_series
    fe, ae = plt.subplots()
    ae.errorbar([1.0, 2.0], [2.0, 3.0], yerr=[0.2, 0.3])
    with pytest.raises(ValueError, match="yerr"):
        fe.update_series(0, 0, x=[1.0, 2.0, 3.0], y=[1.0, 2.0, 3.0])
    fe.apply_patch([])  # figure remains 100% valid

    # 3. Non-finite (NaN, +Inf, -Inf) rejected on update_series
    f_nf, a_nf = plt.subplots()
    a_nf.plot([0.0, 1.0], [1.0, 2.0])
    for bad_val in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="non-finite"):
            f_nf.update_series(0, 0, y=[0.0, bad_val])

    # 4. Exact 64-bit integer vs float equality in RFC 6902 test
    with pytest.raises(ValueError):
        f_nf.apply_patch(
            [
                {"op": "add", "path": "/n", "value": 9007199254740993},
                {"op": "test", "path": "/n", "value": 9007199254740992.0},
                {"op": "remove", "path": "/n"},
            ]
        )

    # 5. Log base=1 and negative-only log limits roll back atomically
    orig_nf = f_nf._handle.to_json()
    for scale, lims in (
        ({"Log": {"base": 10}}, [-10, -1]),
        ({"Log": {"base": 1}}, [1, 10]),
    ):
        with pytest.raises(ValueError):
            f_nf.apply_patch(
                [
                    {"op": "replace", "path": "/axes/0/config/xscale", "value": scale},
                    {"op": "replace", "path": "/axes/0/config/xlim", "value": lims},
                ]
            )
        assert f_nf._handle.to_json() == orig_nf

    # 6. Renumbering live Axes ID is rejected before mutating live figure
    with pytest.raises(ValueError, match="Axes IDs"):
        f_nf.apply_patch([{"op": "replace", "path": "/axes/0/id", "value": 5}])
    a_nf.format(title="Still Live")

    # 7. Foreign Axes ownership check on update_series
    _f_other, a_other = plt.subplots()
    a_other.plot([0.0, 1.0], [3.0, 4.0])
    with pytest.raises(ValueError, match="does not belong"):
        f_nf.update_series(a_other, 0, y=[7.0, 8.0])


def test_qa_regressions_widget_per_view_dedup_unmount_and_detached_animation() -> None:
    import traitlets

    # 1. Widget per-view dedup drops duplicate A1 even after intervening B1
    class _FakeBase(traitlets.HasTraits):
        def set_state(self, sync_data: dict) -> None:
            for k, v in sync_data.items():
                if self.has_trait(k):
                    setattr(self, k, v)

    LiveCls = _build_anywidget_class(
        types.SimpleNamespace(AnyWidget=_FakeBase), traitlets
    )
    f, a = plt.subplots()
    a.plot([0.0, 1.0], [0.0, 1.0])
    w = LiveCls(f, linked_brush=True)
    receipts: list[list] = []
    w.on_selection(lambda d: receipts.append(d["indices"]))
    for view_id, seq in [("A", 1), ("B", 1), ("A", 1), ("A", 2), ("B", 2), ("B", 2)]:
        detail = {"indices": [view_id, seq], "points": [], "mode": "box"}
        w.set_state(
            {
                "selection_event": detail,
                "selected_points": [],
                "_event": {
                    "view": view_id,
                    "seq": seq,
                    "type": "selection",
                    "detail": detail,
                },
            }
        )
    assert receipts == [["A", 1], ["B", 1], ["A", 2], ["B", 2]]

    # 2. Chromium: detached autoplay animation stops immediately (0 detached mutations)
    #    AND linked brushing with NaN / mixed-length series + focus-scoped Escape + single-click lasso
    pw_mod = pytest.importorskip("playwright.sync_api")
    with pw_mod.sync_playwright() as pw:
        browser = _launch_chromium(pw)
        try:
            # 2a. Detached autoplay animation produces 0 frame mutations
            pg = browser.new_page()
            pg.set_content(
                Animation(
                    [np.full((8, 8, 4), i, dtype="uint8") for i in range(10)]
                ).to_embed_html(autoplay=True, fps=20)
            )
            pg.evaluate(
                """() => {
                const el = document.querySelector('.plotato-anim-embed');
                window.__detachedTicks = 0;
                new MutationObserver(() => window.__detachedTicks++).observe(el, {
                    attributes: true, attributeFilter: ['data-mp-current-frame']
                });
                el.remove();
            }"""
            )
            pg.wait_for_timeout(250)
            assert pg.evaluate("() => window.__detachedTicks") == 0
            pg.close()

            # 2b. NaN-preserving orig_len + multi-series source scoping + focus-scoped Escape
            fn, an = plt.subplots(1, 2, figsize=(7.0, 2.7))
            an[0].scatter([3.0, float("nan"), 7.0, 7.0], [3.0, 7.0, 3.0, 7.0])
            an[0].plot([7.0, 3.0, 7.0], [7.0, 3.0, 7.0])
            an[1].plot([3.0, 3.0, 7.0, 7.0], [7.0, 3.0, 7.0, 3.0])
            an[1].bar([3.0, 4.0, 5.0, 6.0], [1.0, 2.0, 3.0, 4.0])
            an[1].scatter([1.0, 2.0, 3.0], [3.0, 4.0, 5.0])
            for ax_i in an:
                ax_i.format(xlim=(0.0, 10.0), ylim=(0.0, 10.0))

            pg2 = browser.new_page(viewport={"width": 1100, "height": 1100})
            pg2.set_content(
                "<script>"
                + plt.embed_html_runtime_js()
                + "</script>"
                + fn.to_embed_html(include_js=False, linked_brush=True)
                + fn.to_embed_html(include_js=False, linked_brush=True)
            )
            roots = pg2.locator(".plotato-embed")
            roots.evaluate_all(
                'rs => rs.forEach(r => { r.__ev = []; r.addEventListener("plotato:selection", e => r.__ev.push(e.detail)); })'
            )

            def _drag(idx: int, pts: list[list[float]]) -> None:
                coords = roots.nth(idx).evaluate(
                    """(r, pts) => {
                    const a = JSON.parse(r.querySelector('script[type="application/json"]').textContent).axes[0];
                    const p = a.plot_box;
                    const v = r.__plotatoGetState().views[0];
                    const m = r.querySelector('svg[data-mp-svg]').getScreenCTM();
                    return pts.map(([x, y]) => {
                        const pt = new DOMPoint(v.tx + v.zx * (p.x + p.width * x / 10), v.ty + v.zy * (p.y + p.height * (1 - y / 10))).matrixTransform(m);
                        return [pt.x, pt.y];
                    });
                }""",
                    pts,
                )
                pg2.mouse.move(coords[0][0], coords[0][1])
                pg2.mouse.down()
                for c in coords[1:]:
                    pg2.mouse.move(c[0], c[1], steps=4)
                pg2.mouse.up()

            # Box-select (3,3) on embed 0: selects row 0 of 4-row scatter and row 1 of 3-row line
            roots.nth(0).locator('[data-mp-action="box-select"]').click()
            _drag(0, [[2.0, 2.0], [4.0, 4.0]])
            pts_hi = roots.nth(0).evaluate(
                """r => Array.from(r.querySelectorAll('.plotato-brush-point')).map(
                    n => `${n.dataset.mpBrushAx}:${n.dataset.mpBrushSeries}:${n.dataset.mpPointIdx}`
                ).sort()"""
            )
            assert pts_hi == ["0:0:0", "0:1:1", "1:0:0", "1:1:0", "1:2:1"]

            # Select on embed 1, press Escape -> clears ONLY embed 1 (embed 0 stays highlighted!)
            roots.nth(1).locator('[data-mp-action="lasso"]').click()
            _drag(1, [[2.0, 2.0], [4.0, 2.0], [4.0, 4.0], [2.0, 4.0], [2.0, 2.0]])
            assert roots.nth(1).locator(".plotato-lasso").count() == 1
            # Single click on embed 1 keeps existing lasso outline intact
            _drag(1, [[5.0, 5.0]])
            assert roots.nth(1).locator(".plotato-lasso").count() == 1
            # Empty lasso drag removes outline cleanly
            _drag(1, [[5.0, 5.0], [6.0, 5.0], [6.0, 6.0], [5.0, 6.0], [5.0, 5.0]])
            assert roots.nth(1).locator(".plotato-lasso").count() == 0
            # Re-select on embed 1 and press Escape -> ONLY embed 1 clears, embed 0 remains active
            _drag(1, [[2.0, 2.0], [4.0, 2.0], [4.0, 4.0], [2.0, 4.0], [2.0, 2.0]])
            pg2.keyboard.press("Escape")
            assert roots.nth(1).locator(".plotato-brush-point").count() == 0
            assert roots.nth(0).locator(".plotato-brush-point").count() == 5
            pg2.close()
        finally:
            browser.close()


@pytest.mark.parametrize("kind", ["twin_x", "twin_y", "extra_twins", "panel", "inset"])
@pytest.mark.parametrize("op", ["replace", "remove"])
@pytest.mark.parametrize("legend", ["none", "parent", "child"])
def test_qa_round2_apply_patch_preserves_all_nested_live_axes_ids(
    kind: str, op: str, legend: str
) -> None:
    fig, ax = plt.subplots()
    if kind == "twin_x":
        child_ax = ax.twinx()
        ptr = "/axes/0/twin_x"
    elif kind == "twin_y":
        child_ax = ax.twiny()
        ptr = "/axes/0/twin_y"
    elif kind == "extra_twins":
        ax.twinx()
        child_ax = ax.twinx()
        ptr = "/axes/0/extra_twins/0"
    elif kind == "inset":
        child_ax = ax.inset_axes([0.1, 0.1, 0.4, 0.4])
        ptr = "/axes/0/insets/0"
    else:
        child_ax = ax.panel("r")
        ptr = "/axes/0/panels/0"

    child_ax.plot([0.0, 1.0], [1.0, 2.0], label="child")
    if legend == "parent":
        ax.plot([0.0, 1.0], [1.0, 2.0], label="parent")
        ax.legend(queue=True)
    elif legend == "child":
        child_ax.legend(queue=True)

    before_json = fig._handle.to_json()
    ax0_json = json.loads(before_json)["axes"][0]
    node = ax0_json[ptr.split("/")[3]]
    if isinstance(node, list):
        node = node[0]
        if "axes" in node and op == "replace":
            ptr += "/axes"
    if op == "replace":
        ptr += "/id"

    with pytest.raises(ValueError):
        fig.apply_patch([{"op": op, "path": ptr, "value": 42}])

    assert fig._handle.to_json() == before_json
    assert len(fig._guide_queue) == int(legend != "none")
    child_ax.format(title="Still Valid")
