"""Wave 4 tests: Interactive 3D HTML embed, optional Jupyter anywidget, and native Rust animation export."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import plotato as plt
from plotato import Animation, FuncAnimation, PlotatoWidget, save_animation
from plotato.widget import (
    HAS_ANYWIDGET,
    HeadlessPlotatoWidget,
    _build_anywidget_class,
    render_widget_html,
)


def _extract_payload(html: str) -> dict:
    m = re.search(
        r'<script\s+type="application/json"[^>]*>(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    assert m is not None, "Missing embedded JSON payload"
    return json.loads(m.group(1))


def _make_3d_figure() -> plt.Figure:
    fig, ax = plt.subplots(1, 1, proj="3d", figsize=(5.0, 4.0))
    u = np.linspace(-2.0, 2.0, 12)
    v = np.linspace(-2.0, 2.0, 12)
    X, Y = np.meshgrid(u, v)
    Z = np.sin(np.hypot(X, Y))
    ax.plot_surface(X, Y, Z, cmap="Viridis", alpha=0.9)
    rng = np.random.default_rng(42)
    ax.scatter3d(
        rng.uniform(-1.5, 1.5, 40),
        rng.uniform(-1.5, 1.5, 40),
        rng.uniform(-0.8, 0.8, 40),
        color="#d62728",
        s=18.0,
        label="Samples",
    )
    t = np.linspace(0.0, 2.0 * np.pi, 30)
    ax.plot3d(
        np.cos(t), np.sin(t), np.linspace(-0.5, 0.5, 30), color="#1f77b4", label="Helix"
    )
    ax.view_init(elev=32.0, azim=-45.0)
    ax.format(
        title="Wave 4 3D Scene", xlabel="X ($x$)", ylabel="Y ($y$)", zlabel="Z ($z$)"
    )
    return fig


# ---------------------------------------------------------------------------
# Part A: Client-Side Interactive 3D Orbit & Zoom in to_embed_html()
# ---------------------------------------------------------------------------


def test_3d_embed_html_payload_hud_and_static_svg_fallback() -> None:
    fig = _make_3d_figure()
    html = fig.to_embed_html()
    payload = _extract_payload(html)

    assert len(payload["axes"]) == 1
    ax0 = payload["axes"][0]
    assert ax0["is_3d"] is True
    assert ax0["camera"]["elev_deg"] == pytest.approx(32.0)
    assert ax0["camera"]["azim_deg"] == pytest.approx(-45.0)
    assert ax0["z_bounds"] is not None
    assert ax0["ticks_3d"]["xlabel"] == "X ($x$)"
    assert ax0["ticks_3d"]["ylabel"] == "Y ($y$)"
    assert ax0["ticks_3d"]["zlabel"] == "Z ($z$)"

    kinds = [s["kind"] for s in ax0["series_3d"]]
    assert "surface" in kinds
    assert "scatter" in kinds
    assert "line" in kinds

    # Static SVG fallback & scoped 3D HUD CSS present
    assert 'data-mp-3d-svg="0"' in html
    assert ".mp-3d-hud" in html
    assert "data-mp-3d-hud" in html
    assert "plotato:camera3d" in html
    assert "plotato:select" in html
    assert "plotato:zoom" in html
    assert "plotato:click" in html


def test_3d_embed_html_bar3d_and_quiver3d_and_wireframe() -> None:
    fig, axs = plt.subplots(1, 2, proj="3d", figsize=(8.0, 3.8))
    plt.bar3d(
        axs[0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.0], 0.6, 0.6, [1.5, 2.5], cmap="Viridis"
    )
    plt.quiver3d(
        axs[1], [0.0, 0.5], [0.0, 0.5], [0.0, 0.5], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5]
    )

    html = fig.to_embed_html()
    payload = _extract_payload(html)
    assert len(payload["axes"]) == 2
    assert payload["axes"][0]["series_3d"][0]["kind"] == "mesh"
    assert payload["axes"][1]["series_3d"][0]["kind"] == "line"


def test_2d_embed_html_has_zero_3d_payload_overhead() -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 1.5], label="2D")
    html = fig.to_embed_html(include_js=False)
    payload = _extract_payload(html)
    ax0 = payload["axes"][0]
    assert ax0["is_3d"] is False
    for forbidden in ("z_bounds", "camera", "ticks_3d", "series_3d"):
        assert forbidden not in ax0
    assert ".mp-3d-hud" not in html
    assert ".mp-3d-canvas" not in html


def test_embed_html_multi_figure_include_js_false_with_3d() -> None:
    fig2d, ax2d = plt.subplots(figsize=(3.5, 2.5))
    ax2d.plot([0, 1, 2], [0, 1, 0])
    fig3d = _make_3d_figure()

    f1 = fig2d.to_embed_html(include_js=False)
    f2 = fig3d.to_embed_html(include_js=False)
    runtime = plt.embed_html_runtime_js()

    assert "window.__plotatoEmbedQueue" in f1
    assert "window.__plotatoEmbedQueue" in f2
    assert "window.__plotatoInitEmbed" in runtime
    assert ".mp-3d-hud" not in f1
    assert ".mp-3d-hud" in f2


def test_embed_js_syntax_and_node_3d_and_2d_interaction_simulation() -> None:
    if shutil.which("node") is None:
        pytest.skip("node not installed")

    # 1. Strict ES syntax check
    runtime_js = plt.embed_html_runtime_js()
    check = subprocess.run(
        ["node", "--check"],
        input=runtime_js,
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == 0, f"node --check failed: {check.stderr}"

    # 2. Simulate 3D orbit/zoom/HUD-reset and 2D click/zoom/select CustomEvents in Node
    fig3d = _make_3d_figure()
    payload3d = _extract_payload(fig3d.to_embed_html(include_js=False))

    fig2d, ax2d = plt.subplots(figsize=(4.0, 3.0))
    ax2d.plot([0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 1.0, 3.0], label="Signal")
    payload2d = _extract_payload(fig2d.to_embed_html(include_js=False))

    harness = r"""
const fs = require("fs");
const vm = require("vm");
const embedJs = fs.readFileSync(process.argv[1], "utf8");
const payload3d = JSON.parse(process.argv[2]);
const payload2d = JSON.parse(process.argv[3]);

function makeMockElement(tag) {
  const listeners = new Map();
  const attrs = new Map();
  const children = [];
  const el = {
    tagName: tag.toUpperCase(),
    className: "",
    id: "",
    textContent: "",
    innerHTML: "",
    dataset: {},
    style: {},
    children,
    namespaceURI: "http://www.w3.org/2000/svg",
    setAttribute(k, v) { attrs.set(k, String(v)); if (k === "id") el.id = String(v); },
    getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
    removeAttribute(k) { attrs.delete(k); },
    appendChild(c) { children.push(c); c.parentNode = el; return c; },
    removeChild(c) { const i = children.indexOf(c); if (i >= 0) children.splice(i, 1); },
    addEventListener(ev, fn) {
      if (!listeners.has(ev)) listeners.set(ev, []);
      listeners.get(ev).push(fn);
    },
    removeEventListener(ev, fn) {
      const list = listeners.get(ev) || [];
      const i = list.indexOf(fn);
      if (i >= 0) list.splice(i, 1);
    },
    dispatchEvent(ev) {
      const list = listeners.get(ev.type) || [];
      for (const fn of list) fn(ev);
      if (ev.bubbles && el.parentNode && el.parentNode.dispatchEvent) {
        el.parentNode.dispatchEvent(ev);
      }
      return true;
    },
    getBoundingClientRect() { return { left: 0, top: 0, width: 400, height: 300 }; },
    contains(other) { return other === el || children.some(c => c.contains && c.contains(other)); },
    querySelector(sel) { return el.querySelectorAll(sel)[0] || null; },
    querySelectorAll(sel) {
      const out = [];
      function match(node) {
        if (sel.startsWith("[") && sel.endsWith("]")) {
          const inner = sel.slice(1, -1);
          const eq = inner.indexOf("=");
          if (eq >= 0) {
            const k = inner.slice(0, eq);
            const v = inner.slice(eq + 1).replace(/^"|"$/g, "");
            return node.getAttribute(k) === v;
          }
          return node.getAttribute(inner) !== null;
        }
        if (sel.startsWith("svg[")) return node.tagName === "SVG";
        if (sel.startsWith("canvas[")) return node.tagName === "CANVAS";
        return false;
      }
      function walk(node) {
        for (const c of node.children) {
          if (match(c)) out.push(c);
          walk(c);
        }
      }
      walk(el);
      return out;
    },
    getContext() {
      let drawOps = 0;
      const ctx = {
        setTransform() {},
        clearRect() {},
        fillRect() { drawOps++; },
        beginPath() {},
        moveTo() {},
        lineTo() {},
        closePath() {},
        arc() {},
        fill() { drawOps++; },
        stroke() { drawOps++; },
        fillText() { drawOps++; },
        save() {},
        restore() {},
        translate() {},
        rotate() {},
        get _drawOps() { return drawOps; }
      };
      el._ctx = ctx;
      return ctx;
    }
  };
  return el;
}

function runScenario(payload, mode) {
  const elementsById = new Map();
  const rootId = "plotato-embed-" + payload.container_id;
  const root = makeMockElement("div");
  root.setAttribute("id", rootId);
  const stage = makeMockElement("div");
  stage.setAttribute("data-mp-stage", "1");
  const svg = makeMockElement("svg");
  svg.setAttribute("data-mp-svg", "1");
  const svg3d = makeMockElement("g");
  svg3d.setAttribute("data-mp-3d-svg", "0");
  svg.appendChild(svg3d);
  stage.appendChild(svg);
  const status = makeMockElement("span");
  status.setAttribute("data-mp-status", "1");
  root.appendChild(status);
  root.appendChild(stage);
  const dataEl = makeMockElement("script");
  dataEl.setAttribute("id", rootId + "-data");
  dataEl.textContent = JSON.stringify(payload);

  elementsById.set(rootId, root);
  elementsById.set(rootId + "-data", dataEl);

  const emitted = [];
  for (const name of ["plotato:camera3d", "plotato:zoom", "plotato:click", "plotato:select"]) {
    root.addEventListener(name, (ev) => emitted.push({ type: name, detail: ev.detail }));
  }

  class MockCustomEvent {
    constructor(type, opts) {
      this.type = type;
      this.detail = opts ? opts.detail : undefined;
      this.bubbles = !!(opts && opts.bubbles);
    }
  }

  const sandbox = {
    window: { devicePixelRatio: 1 },
    document: {
      getElementById: (id) => elementsById.get(id) || null,
      createElement: (tag) => makeMockElement(tag),
      createElementNS: (_ns, tag) => makeMockElement(tag),
      createDocumentFragment: () => makeMockElement("frag"),
      addEventListener() {}
    },
    CustomEvent: MockCustomEvent,
    requestAnimationFrame: (cb) => cb(),
    console,
    Math, Number, String, Array, Map, Set, Object, JSON, Date, parseInt, parseFloat, isNaN
  };
  vm.runInNewContext(embedJs, sandbox);
  sandbox.window.__plotatoInitEmbed(rootId);

  if (mode === "3d") {
    const canvas = stage.querySelector('[data-mp-3d-canvas="0"]');
    const hud = stage.querySelector('[data-mp-3d-hud="0"]');
    const readout = hud.querySelector('[data-mp-3d-readout="0"]');
    const resetBtn = hud.querySelector('[data-mp-3d-reset="0"]');
    const initDisplay = svg3d.style.display || "";
    const initHudText = readout.textContent;

    // Orbit drag
    canvas.dispatchEvent({ type: "pointerdown", pointerId: 1, pointerType: "mouse", button: 0, clientX: 100, clientY: 100 });
    canvas.dispatchEvent({ type: "pointermove", pointerId: 1, pointerType: "mouse", clientX: 160, clientY: 130 });
    canvas.dispatchEvent({ type: "pointerup", pointerId: 1, pointerType: "mouse", clientX: 160, clientY: 130 });
    const afterDragActive = canvas.dataset.mp3dActive;
    const afterDragSvgDisplay = svg3d.style.display;
    const afterDragHudText = readout.textContent;
    const drawOps = canvas._ctx ? canvas._ctx._drawOps : 0;

    // Wheel zoom
    canvas.dispatchEvent({ type: "wheel", deltaY: -100, preventDefault() {} });

    // HUD Reset button restores static SVG
    resetBtn.dispatchEvent({ type: "click", stopPropagation() {} });
    const afterResetActive = canvas.dataset.mp3dActive;
    const afterResetSvgDisplay = svg3d.style.display;

    return {
      initDisplay,
      initHudText,
      afterDragActive,
      afterDragSvgDisplay,
      afterDragHudText,
      drawOps,
      afterResetActive,
      afterResetSvgDisplay,
      emitted
    };
  } else {
    // 2D click
    svg.dispatchEvent({ type: "pointerdown", pointerId: 1, pointerType: "mouse", button: 0, clientX: 200, clientY: 150 });
    svg.dispatchEvent({ type: "pointerup", pointerId: 1, pointerType: "mouse", clientX: 200, clientY: 150 });
    // 2D wheel zoom
    svg.dispatchEvent({ type: "wheel", deltaY: -120, clientX: 200, clientY: 150, preventDefault() {} });
    // 2D Shift+drag box select + zoom
    svg.dispatchEvent({ type: "pointerdown", pointerId: 2, pointerType: "mouse", button: 0, shiftKey: true, clientX: 120, clientY: 100 });
    svg.dispatchEvent({ type: "pointermove", pointerId: 2, pointerType: "mouse", shiftKey: true, clientX: 280, clientY: 220 });
    svg.dispatchEvent({ type: "pointerup", pointerId: 2, pointerType: "mouse", shiftKey: true, clientX: 280, clientY: 220 });
    return { emitted };
  }
}

const r3 = runScenario(payload3d, "3d");
const r2 = runScenario(payload2d, "2d");
console.log(JSON.stringify({ r3, r2 }));
"""
    with tempfile.TemporaryDirectory() as tmp:
        runtime_path = Path(tmp) / "embed_runtime.js"
        runtime_path.write_text(runtime_js, encoding="utf-8")
        proc = subprocess.run(
            [
                "node",
                "-e",
                harness,
                str(runtime_path),
                json.dumps(payload3d),
                json.dumps(payload2d),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    assert proc.returncode == 0, f"Node harness failed: {proc.stderr}"
    res = json.loads(proc.stdout)

    r3 = res["r3"]
    assert r3["initDisplay"] == ""  # static SVG visible initially!
    assert "azim -45°" in r3["initHudText"] and "elev 32°" in r3["initHudText"]
    assert r3["afterDragActive"] == "1"
    assert r3["afterDragSvgDisplay"] == "none"
    assert r3["afterDragHudText"] != r3["initHudText"]
    assert r3["drawOps"] > 50
    assert r3["afterResetActive"] == "0"
    assert r3["afterResetSvgDisplay"] == ""

    cam_events = [e for e in r3["emitted"] if e["type"] == "plotato:camera3d"]
    assert len(cam_events) >= 3
    assert cam_events[0]["detail"]["azim"] != pytest.approx(-45.0)
    assert cam_events[-1]["detail"]["reset"] is True
    assert cam_events[-1]["detail"]["azim"] == pytest.approx(-45.0)
    assert cam_events[-1]["detail"]["elev"] == pytest.approx(32.0)

    r2 = res["r2"]
    ev_types = [e["type"] for e in r2["emitted"]]
    assert "plotato:click" in ev_types
    assert "plotato:zoom" in ev_types
    assert "plotato:select" in ev_types


# ---------------------------------------------------------------------------
# Part B: Optional Bidirectional Jupyter anywidget
# ---------------------------------------------------------------------------


def test_widget_esm_valid_syntax_and_protocol_in_node() -> None:
    if shutil.which("node") is None:
        pytest.skip("node not installed")

    check = subprocess.run(
        ["node", "--input-type=module", "--check"],
        input=PlotatoWidget._esm,
        text=True,
        capture_output=True,
        check=False,
    )
    assert check.returncode == 0, f"PlotatoWidget._esm syntax error: {check.stderr}"
    assert "plotato:select" in PlotatoWidget._esm
    assert "plotato:zoom" in PlotatoWidget._esm
    assert "plotato:click" in PlotatoWidget._esm
    assert "plotato:camera3d" in PlotatoWidget._esm
    assert "change:html" in PlotatoWidget._esm


def test_widget_graceful_import_error_when_anywidget_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.plot([0, 1, 2], [0, 1, 4])

    if not HAS_ANYWIDGET:
        with pytest.raises(ImportError, match="pip install anywidget"):
            PlotatoWidget(fig)
        with pytest.raises(ImportError, match="pip install anywidget"):
            fig.to_widget()
    else:
        w = fig.to_widget(width=500, height=350)
        assert isinstance(w, PlotatoWidget)
        assert "plotato-embed" in w.html


def test_widget_callbacks_update_and_mocked_anywidget_traitlet_sync() -> None:
    import traitlets

    fig1, ax1 = plt.subplots(figsize=(3.5, 2.5))
    ax1.plot([0, 1, 2], [1, 3, 2], label="Run 1")

    fig2, ax2 = plt.subplots(figsize=(3.5, 2.5))
    ax2.plot([0, 1, 2], [4, 2, 5], label="Run 2")

    # 1. Headless widget contract
    hw = HeadlessPlotatoWidget(fig1, width=600, height=400)
    assert "width:600px" in hw.html
    assert "height:400px" in hw.html
    assert "Run 1" in hw._repr_html_()

    selected_log: list = []
    zoom_log: list = []
    click_log: list = []
    cam_log: list = []

    hw.on_select(selected_log.append)
    hw.on_zoom(zoom_log.append)
    hw.on_click(click_log.append)
    hw.on_camera_change(cam_log.append)

    hw.dispatch_event(
        "plotato:select", {"points": [{"x": 1.0, "y": 3.0, "series_idx": 0}]}
    )
    hw.dispatch_event(
        "plotato:zoom", {"axes_id": 0, "xlim": [0.2, 1.8], "ylim": [0.5, 3.5]}
    )
    hw.dispatch_event(
        "plotato:click", {"axes_id": 0, "x": 1.0, "y": 3.0, "snapped": True}
    )
    hw.dispatch_event(
        "plotato:camera3d", {"axes_id": 0, "elev": 40.0, "azim": -30.0, "zoom": 1.25}
    )

    assert len(selected_log) == 1 and selected_log[0][0]["x"] == 1.0
    assert hw.selected_points[0]["y"] == 3.0
    assert zoom_log[0]["xlim"]["0"] == [0.2, 1.8]
    assert zoom_log[0]["ylim"]["0"] == [0.5, 3.5]
    assert click_log[0]["snapped"] is True
    assert cam_log[0]["0"]["elev"] == 40.0
    assert cam_log[0]["0"]["zoom"] == 1.25

    hw.update(fig2)
    assert "Run 2" in hw.html

    # Static non-interactive mode
    static_html = render_widget_html(fig1, width="100%", dpi=72, interactive=False)
    assert "data:image/png;base64," in static_html
    assert "width:100%" in static_html

    # 2. Mocked anywidget.AnyWidget subclass backed by real traitlets.HasTraits
    class _FakeAnyWidgetModule:
        class AnyWidget(traitlets.HasTraits):
            pass

    LiveCls = _build_anywidget_class(_FakeAnyWidgetModule, traitlets)
    lw = LiveCls(fig1, width=520)
    assert lw.HAS_ANYWIDGET is True
    assert "Run 1" in lw.html

    live_events: list[tuple[str, object]] = []
    cb_sel = lw.on_select(lambda pts: live_events.append(("select", pts)))
    lw.on_zoom(lambda lims: live_events.append(("zoom", lims)))
    lw.on_click(lambda ev: live_events.append(("click", ev)))
    lw.on_camera_change(lambda cam: live_events.append(("camera", cam)))

    # Simulate frontend traitlet sync assignments directly
    lw.selected_points = [{"x": 2.0, "y": 2.0}]
    lw.xlim = {"0": [0.0, 1.5]}
    lw.click_event = {"axes_id": 0, "x": 2.0, "y": 2.0}
    lw.camera_3d = {"0": {"elev": 25.0, "azim": 60.0, "zoom": 1.1}}

    assert [k for k, _ in live_events] == ["select", "zoom", "click", "camera"]

    # Callback removal
    lw.on_select(cb_sel, remove=True)
    lw.selected_points = [{"x": 0.0, "y": 1.0}]
    assert sum(1 for k, _ in live_events if k == "select") == 1

    # In-place update
    lw.update(fig2)
    assert "Run 2" in lw.html


# ---------------------------------------------------------------------------
# Part C: Fast Native Rust Animation Export (APNG, GIF89a, zero-copy MP4)
# ---------------------------------------------------------------------------


def test_func_animation_native_apng_gif_and_repr_html(tmp_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    x = np.linspace(0.0, 2.0 * np.pi, 48)

    def update(frame: int) -> None:
        ax.clear()
        ax.plot(x, np.sin(x + 0.4 * frame), color="#2b5b84", linewidth=2.0)
        ax.format(xlim=(0.0, 2.0 * np.pi), ylim=(-1.2, 1.2), title=f"Step {frame}")

    anim = FuncAnimation(fig, update, frames=8, fps=20, dpi=96, backend="cpu")

    # 1. APNG file & bytes verification via PIL
    apng_path = tmp_path / "wave.apng"
    anim.save(apng_path)
    assert apng_path.exists()
    apng_raw = apng_path.read_bytes()
    assert apng_raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert b"acTL" in apng_raw and b"fcTL" in apng_raw
    with Image.open(apng_path) as im:
        assert getattr(im, "n_frames", 1) == 8
        w, h = im.size
        assert w > 100 and h > 80
        im.seek(0)
        f0 = np.asarray(im.convert("RGBA"))
        im.seek(4)
        f4 = np.asarray(im.convert("RGBA"))
        assert not np.array_equal(f0, f4)
        assert im.info.get("duration", 0) > 0

    assert anim.to_apng_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # 2. GIF89a file & bytes verification via PIL
    gif_path = tmp_path / "wave.gif"
    anim.save(gif_path)
    assert gif_path.exists()
    gif_raw = gif_path.read_bytes()
    assert gif_raw.startswith(b"GIF89a")
    assert b"NETSCAPE2.0" in gif_raw
    with Image.open(gif_path) as im:
        assert im.format == "GIF"
        assert getattr(im, "n_frames", 1) == 8
        assert im.size == (w, h)
        im.seek(0)
        g0 = np.asarray(im.convert("RGBA"))
        im.seek(4)
        g4 = np.asarray(im.convert("RGBA"))
        assert not np.array_equal(g0, g4)
        assert im.info.get("duration", 0) == 50  # 1000 / 20fps

    assert anim.to_gif_bytes().startswith(b"GIF89a")

    # 3. _repr_html_() inline APNG preview
    repr_html = anim._repr_html_()
    assert 'src="data:image/apng;base64,' in repr_html
    b64_part = repr_html.split("data:image/apng;base64,", 1)[1].split('"', 1)[0]
    decoded = base64.b64decode(b64_part)
    assert decoded[:8] == b"\x89PNG\r\n\x1a\n"
    assert b"acTL" in decoded


def test_save_animation_from_figures_and_callback(tmp_path: Path) -> None:
    figs = []
    x = np.linspace(0.0, 2.0 * np.pi, 32)
    for k in range(5):
        f, ax = plt.subplots(figsize=(2.8, 2.0))
        ax.plot(x, np.cos(x + 0.5 * k))
        ax.format(xlim=(0.0, 2.0 * np.pi), ylim=(-1.2, 1.2))
        figs.append(f)

    gif_out = tmp_path / "from_figs.gif"
    save_animation(figs, gif_out, fps=24, dpi=80)
    with Image.open(gif_out) as im:
        assert im.format == "GIF"
        assert getattr(im, "n_frames", 1) == 5

    # Animation wrapper
    anim = Animation(figs, fps=25, dpi=80)
    apng_out = tmp_path / "from_anim.apng"
    anim.save(apng_out)
    with Image.open(apng_out) as im:
        assert getattr(im, "n_frames", 1) == 5

    # Callback mode via save_animation
    cb_fig, cb_ax = plt.subplots(figsize=(2.8, 2.0))

    def _cb(i: int) -> None:
        cb_ax.clear()
        cb_ax.plot(x, np.sin(x + 0.4 * i))
        cb_ax.format(xlim=(0.0, 2.0 * np.pi), ylim=(-1.2, 1.2))

    cb_out = tmp_path / "from_cb.apng"
    save_animation(_cb, cb_out, fig=cb_fig, frames=4, fps=16, dpi=80)
    with Image.open(cb_out) as im:
        assert getattr(im, "n_frames", 1) == 4


def test_animation_mp4_zero_copy_ffmpeg_and_missing_ffmpeg_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fig, ax = plt.subplots(figsize=(3.0, 2.2))
    x = np.linspace(0.0, 2.0 * np.pi, 32)

    def update(frame: int) -> None:
        ax.clear()
        ax.plot(x, np.sin(x + 0.5 * frame))
        ax.format(xlim=(0.0, 2.0 * np.pi), ylim=(-1.2, 1.2))

    anim = FuncAnimation(fig, update, frames=6, fps=24, dpi=96, backend="cpu")

    if shutil.which("ffmpeg") is not None:
        mp4_path = tmp_path / "wave.mp4"
        anim.save(mp4_path)
        assert mp4_path.exists()
        raw = mp4_path.read_bytes()
        assert len(raw) > 1000
        assert b"ftyp" in raw[:64]

    # Missing ffmpeg yields a clear RuntimeError
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        anim.save(tmp_path / "no_ffmpeg.mp4")


def test_animation_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="fps"):
        Animation([], fps=0)
    with pytest.raises(ValueError, match="0 frames"):
        Animation([], fps=20).to_apng_bytes()
    with pytest.raises(ValueError, match="0 frames"):
        Animation([], fps=20).to_gif_bytes()
    f1 = np.zeros((16, 16, 4), dtype=np.uint8)
    f2 = np.zeros((20, 16, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="do not match"):
        Animation([f1, f2], fps=20).to_apng_bytes()


# ---------------------------------------------------------------------------
# Audit Regression Tests (All 10 Findings)
# ---------------------------------------------------------------------------


def test_audit1_gif_preserves_frame7_transparency_single_pixel_and_dark_shades() -> (
    None
):
    import io

    # 1. Nine 8x8 white frames with frame 7 red + 1 transparent pixel
    frames = [
        np.full((8, 8, 4), [255, 255, 255, 255], dtype=np.uint8) for _ in range(9)
    ]
    f7 = np.full((8, 8, 4), [220, 20, 30, 255], dtype=np.uint8)
    f7[0, 0] = [0, 0, 0, 0]
    frames[7] = f7

    raw = Animation(frames, fps=10).to_gif_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        assert im.n_frames == 9
        im.seek(7)
        arr7 = np.asarray(im.convert("RGBA"))
        assert arr7[0, 0, 3] == 0
        assert tuple(arr7[0, 1]) == (220, 20, 30, 255)

    # 2. Single black pixel at (1, 1) in 128x128 white image
    f_single = np.full((128, 128, 4), [255, 255, 255, 255], dtype=np.uint8)
    f_single[1, 1] = [0, 0, 0, 255]
    raw2 = Animation([f_single], fps=10).to_gif_bytes()
    with Image.open(io.BytesIO(raw2)) as im:
        arr = np.asarray(im.convert("RGBA"))
        assert tuple(arr[1, 1]) == (0, 0, 0, 255)
        assert tuple(arr[0, 0]) == (255, 255, 255, 255)

    # 3. Distinct #000000 vs #070707 never collapsed by 5-bit LUT
    f_shades = np.full((4, 4, 4), [255, 255, 255, 255], dtype=np.uint8)
    f_shades[0, 0] = [0, 0, 0, 255]
    f_shades[0, 1] = [7, 7, 7, 255]
    raw3 = Animation([f_shades], fps=10).to_gif_bytes()
    with Image.open(io.BytesIO(raw3)) as im:
        arr = np.asarray(im.convert("RGBA"))
        assert tuple(arr[0, 0]) == (0, 0, 0, 255)
        assert tuple(arr[0, 1]) == (7, 7, 7, 255)


def test_audit2_func_animation_no_callback_replay_on_external_fallback(
    tmp_path: Path,
) -> None:
    from matplotlib.figure import Figure as MplFigure

    # 1. Mixed native + external at index 1
    calls: list[object] = []
    progress: list[tuple[int, int]] = []

    def init_fn() -> None:
        calls.append("init")

    def update_mixed(i: int):
        calls.append(i)
        if i == 1:
            mf = MplFigure(figsize=(3.0, 2.0))
            ax = mf.add_subplot(111)
            ax.plot([0, 1], [0, 1])
            return plt.external.from_matplotlib(mf, dpi=72)
        f, ax = plt.subplots(figsize=(3.0, 2.0))
        ax.plot([0, 1, 2], [0, float(i + 1), 1])
        return f

    anim = FuncAnimation(
        None, update_mixed, frames=3, init_func=init_fn, fps=10, dpi=72
    )
    out_apng = tmp_path / "mixed.apng"
    anim.save(
        out_apng, progress_callback=lambda idx, total: progress.append((idx, total))
    )
    assert calls == ["init", 0, 1, 2]
    assert progress == [(0, 3), (1, 3), (2, 3)]
    with Image.open(out_apng) as im:
        assert im.n_frames == 3

    # 2. Wholly external animation must also call init and each frame exactly once
    calls_ext: list[object] = []

    def init_ext() -> None:
        calls_ext.append("init")

    def update_ext(i: int):
        calls_ext.append(i)
        mf = MplFigure(figsize=(3.0, 2.0))
        ax = mf.add_subplot(111)
        ax.plot([0, 1], [0, float(i + 1)])
        return plt.external.from_matplotlib(mf, dpi=72)

    anim_ext = FuncAnimation(
        None, update_ext, frames=3, init_func=init_ext, fps=10, dpi=72
    )
    out_gif = tmp_path / "ext.gif"
    anim_ext.save(out_gif)
    assert calls_ext == ["init", 0, 1, 2]
    with Image.open(out_gif) as im:
        assert im.n_frames == 3


def test_audit3_dense_3d_mesh_connectivity_and_line3d_nan_break() -> None:
    # 1. Planar 111x111 grid split into 24,200 triangles must keep full connected area
    nr, nc = 111, 111
    xs = np.linspace(0.0, 1.0, nc)
    ys = np.linspace(0.0, 1.0, nr)
    X, Y = np.meshgrid(xs, ys)
    verts = np.column_stack([X.ravel(), Y.ravel(), np.full(nr * nc, 0.5)])
    tris = []
    for r in range(nr - 1):
        for c in range(nc - 1):
            v00 = r * nc + c
            v01 = v00 + 1
            v10 = v00 + nc
            v11 = v10 + 1
            tris.append([v00, v01, v11])
            tris.append([v00, v11, v10])
    fig_m, ax_m = plt.subplots(1, 1, proj="3d", figsize=(4.5, 3.8))
    ax_m.plot_trisurf(verts, np.asarray(tris, dtype=np.int64), face_color="#2b5b84")
    p_m = _extract_payload(fig_m.to_embed_html(include_js=False))
    mesh = p_m["axes"][0]["series_3d"][0]
    out_v = np.asarray(mesh["vertices"], dtype=np.float64)
    out_t = np.asarray([t["i"] for t in mesh["tris"]], dtype=np.int64)
    assert len(out_t) <= 12_000
    v0 = out_v[out_t[:, 0], :2]
    v1 = out_v[out_t[:, 1], :2]
    v2 = out_v[out_t[:, 2], :2]
    tri_areas = 0.5 * np.abs(
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )
    bbox_area = (out_v[:, 0].max() - out_v[:, 0].min()) * (
        out_v[:, 1].max() - out_v[:, 1].min()
    )
    assert tri_areas.sum() == pytest.approx(bbox_area, rel=1e-3)

    # 2. 19,999-point Line3D with y[9999] = NaN must not bridge across index 9999
    n = 19_999
    lx = np.linspace(0.0, 1.0, n)
    ly = np.where(np.arange(n) < 9999, 0.0, 1.0)
    ly[9999] = np.nan
    lz = np.full(n, 0.5)
    fig_l, ax_l = plt.subplots(1, 1, proj="3d", figsize=(4.5, 3.8))
    ax_l.plot3d(lx, ly, lz, color="#d62728")
    p_l = _extract_payload(fig_l.to_embed_html(include_js=False))
    line = p_l["axes"][0]["series_3d"][0]
    l_pts = np.asarray(line["points"], dtype=np.float64)
    for a, b in line["segments"]:
        assert abs(l_pts[a, 1] - l_pts[b, 1]) < 0.1


def test_audit4_dense_2d_source_point_indices_and_sampled_selection() -> None:
    if shutil.which("node") is None:
        pytest.skip("node not installed")

    n = 20_000
    x = np.linspace(0.0, 1.0, n)
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot(x, x, label="Diag")
    payload = _extract_payload(fig.to_embed_html(include_js=False))
    ser = payload["axes"][0]["series_2d"][0]
    assert ser["total_points"] == 20_000
    assert ser["point_indices"][0] == 0
    assert ser["point_indices"][-1] == 19_999

    pb = payload["axes"][0]["plot_box"]
    fig_w = payload["figure_width_pt"]
    fig_h = payload["figure_height_pt"]
    # Click at top-right corner of plot_box (x=1, y=1 -> last point index 19999)
    box_x0 = (pb["x"] / fig_w) * 400.0
    box_y0 = (pb["y"] / fig_h) * 300.0
    box_x1 = ((pb["x"] + pb["width"]) / fig_w) * 400.0
    box_y1 = ((pb["y"] + pb["height"]) / fig_h) * 300.0
    click_x = box_x1
    click_y = box_y0

    script = r"""
const fs = require("fs");
const vm = require("vm");
const embedJs = fs.readFileSync(process.argv[1], "utf8");
const payload = JSON.parse(process.argv[2]);
const boxX0 = Number(process.argv[3]);
const boxY0 = Number(process.argv[4]);
const boxX1 = Number(process.argv[5]);
const boxY1 = Number(process.argv[6]);
const clickX = boxX1;
const clickY = boxY0;

function makeEl(tag) {
  const listeners = new Map(), attrs = new Map(), children = [];
  const el = {
    tagName: tag.toUpperCase(), className: "", id: "", textContent: "", innerHTML: "", dataset: {}, style: {}, children,
    namespaceURI: "http://www.w3.org/2000/svg",
    setAttribute(k, v) { attrs.set(k, String(v)); if (k === "id") el.id = String(v); },
    getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
    removeAttribute(k) { attrs.delete(k); },
    appendChild(c) { children.push(c); c.parentNode = el; return c; },
    addEventListener(ev, fn) { if (!listeners.has(ev)) listeners.set(ev, []); listeners.get(ev).push(fn); },
    dispatchEvent(ev) { for (const fn of (listeners.get(ev.type) || [])) fn(ev); if (ev.bubbles && el.parentNode) el.parentNode.dispatchEvent(ev); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 400, height: 300 }; },
    querySelector(sel) { return el.querySelectorAll(sel)[0] || null; },
    querySelectorAll(sel) {
      const out = [];
      function walk(n) {
        for (const c of n.children) {
          if (sel.startsWith("svg[") && c.tagName === "SVG") out.push(c);
          else if (sel.startsWith("[") && sel.endsWith("]")) {
            const inner = sel.slice(1, -1), eq = inner.indexOf("=");
            if (eq >= 0) {
              const k = inner.slice(0, eq), v = inner.slice(eq + 1).replace(/^"|"$/g, "");
              if (c.getAttribute(k) === v) out.push(c);
            }
          }
          walk(c);
        }
      }
      walk(el);
      return out;
    }
  };
  return el;
}

const rootId = "plotato-embed-" + payload.container_id;
const root = makeEl("div"); root.setAttribute("id", rootId);
const stage = makeEl("div"); stage.setAttribute("data-mp-stage", "1");
const svg = makeEl("svg"); svg.setAttribute("data-mp-svg", "1");
stage.appendChild(svg); root.appendChild(stage);
const dataEl = makeEl("script"); dataEl.setAttribute("id", rootId + "-data"); dataEl.textContent = JSON.stringify(payload);
const byId = new Map([[rootId, root], [rootId + "-data", dataEl]]);
const emitted = [];
for (const ev of ["plotato:click", "plotato:select"]) {
  root.addEventListener(ev, e => emitted.push({ type: ev, detail: e.detail }));
}
class MockCE { constructor(t, o) { this.type = t; this.detail = o && o.detail; this.bubbles = !!(o && o.bubbles); } }
const sb = {
  window: {}, CustomEvent: MockCE,
  document: { getElementById: id => byId.get(id) || null, createElement: makeEl, createElementNS: (_, t) => makeEl(t), addEventListener() {} },
  Math, Number, String, Array, Map, Set, Object, JSON, Date, parseInt, parseFloat, isNaN
};
vm.runInNewContext(embedJs, sb);
sb.window.__plotatoInitEmbed(rootId);

// Click last point
svg.dispatchEvent({ type: "pointerdown", pointerId: 1, pointerType: "mouse", button: 0, clientX: clickX, clientY: clickY });
svg.dispatchEvent({ type: "pointerup", pointerId: 1, pointerType: "mouse", clientX: clickX, clientY: clickY });
// Brush whole plot box
svg.dispatchEvent({ type: "pointerdown", pointerId: 2, pointerType: "mouse", button: 0, shiftKey: true, clientX: boxX0, clientY: boxY0 });
svg.dispatchEvent({ type: "pointermove", pointerId: 2, pointerType: "mouse", shiftKey: true, clientX: boxX1, clientY: boxY1 });
svg.dispatchEvent({ type: "pointerup", pointerId: 2, pointerType: "mouse", shiftKey: true, clientX: boxX1, clientY: boxY1 });
console.log(JSON.stringify(emitted));
"""
    with tempfile.TemporaryDirectory() as tmp:
        runtime_path = Path(tmp) / "embed_runtime.js"
        runtime_path.write_text(plt.embed_html_runtime_js(), encoding="utf-8")
        proc = subprocess.run(
            [
                "node",
                "-e",
                script,
                str(runtime_path),
                json.dumps(payload),
                str(box_x0),
                str(box_y0),
                str(box_x1),
                str(box_y1),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    events = json.loads(proc.stdout)
    click_ev = next(e["detail"] for e in events if e["type"] == "plotato:click")
    sel_ev = next(e["detail"] for e in events if e["type"] == "plotato:select")
    assert click_ev["snapped"] is True
    assert click_ev["point_idx"] == 19_999
    assert sel_ev["sampled"] is True
    assert sel_ev["complete"] is False
    assert sel_ev["total_points"] == 20_000
    assert sel_ev["sampled_points"] == 2_000
    assert sel_ev["points"][-1]["point_idx"] == 19_999


def test_audit5_widget_sync_single_zoom_repeated_clicks_and_update_resets_state() -> (
    None
):
    import traitlets

    class _FakeDOMWidget(traitlets.HasTraits):
        def set_state(self, sync_data: dict) -> None:
            with self.hold_trait_notifications():
                for k, v in sync_data.items():
                    if self.has_trait(k):
                        setattr(self, k, v)

    class _FakeAnyWidgetMod:
        AnyWidget = _FakeDOMWidget

    LiveCls = _build_anywidget_class(_FakeAnyWidgetMod, traitlets)
    fig1, ax1 = plt.subplots(figsize=(3.0, 2.0))
    ax1.plot([0, 1, 2], [0, 1, 0])
    fig2, ax2 = plt.subplots(figsize=(3.0, 2.0))
    ax2.plot([0, 1, 2], [2, 1, 2])

    w = LiveCls(fig1)
    zooms: list = []
    clicks: list = []
    w.on_zoom(zooms.append)
    w.on_click(clicks.append)

    # 1. One set_state containing BOTH xlim and ylim fires EXACTLY ONE zoom callback
    w.set_state({"xlim": {"0": [0.1, 1.9]}, "ylim": {"0": [-0.2, 1.2]}})
    assert len(zooms) == 1
    assert zooms[0]["xlim"]["0"] == [0.1, 1.9]
    assert zooms[0]["ylim"]["0"] == [-0.2, 1.2]

    # 2. One sequenced zoom batch also fires EXACTLY ONE zoom callback
    w.set_state(
        {
            "xlim": {"0": [0.2, 1.8]},
            "ylim": {"0": [-0.1, 1.1]},
            "_event": {"seq": 1, "type": "zoom", "detail": {"axes_id": 0}},
        }
    )
    assert len(zooms) == 2

    # 3. Two identical 3D clicks (same detail, incrementing seq) fire TWO click callbacks
    same_click = {"axes_id": 0, "elev": 30.0, "azim": -45.0, "is_3d": True}
    w.set_state(
        {
            "click_event": same_click,
            "_event": {"seq": 2, "type": "click", "detail": same_click},
        }
    )
    w.set_state(
        {
            "click_event": same_click,
            "_event": {"seq": 3, "type": "click", "detail": same_click},
        }
    )
    assert len(clicks) == 2

    # 4. update(fig2) resets stale interaction state without firing spurious callbacks
    w.update(fig2)
    assert w.xlim == {}
    assert w.ylim == {}
    assert w.click_event == {}
    assert w.selected_points == []
    assert w.camera_3d == {}
    assert len(zooms) == 2
    assert len(clicks) == 2


def test_audit6_and_audit8_widget_dual_mount_dispose_and_raf_cancel_in_node() -> None:
    if shutil.which("node") is None:
        pytest.skip("node not installed")

    fig3d = _make_3d_figure()
    widget_html = render_widget_html(fig3d, interactive=True)
    # Fix 9 check: zero executable non-JSON script tags in widget HTML
    assert "<script>" not in widget_html
    assert 'type="application/json"' in widget_html

    # Transform ESM `export function render` into a runnable CommonJS snippet for Node VM testing
    esm_src = PlotatoWidget._esm.replace(
        "export function render", "function render"
    ).replace("export default { render };", "globalThis.__renderedModule = { render };")

    test_js = r"""
const vm = require("vm");
// Sources are passed as file paths: the ESM exceeds Linux's per-argument limit.
const esmCode = require("fs").readFileSync(process.argv[1], "utf8");
const htmlSnippet = require("fs").readFileSync(process.argv[2], "utf8");

function makeDOM(docKeyListeners) {
  function parseEmbedHtml(html, parent) {
    // Minimal parser creating the .plotato-embed root, <style>, <svg><g data-mp-3d-svg="0"></g></svg>, and JSON script
    const rootMatch = html.match(/<div\s+class="plotato-embed"\s+id="([^"]+)"/);
    const jsonMatch = html.match(/<script\s+type="application\/json"\s+id="([^"]+)">([\s\S]*?)<\/script>/);
    const styleMatch = html.match(/<style>([\s\S]*?)<\/style>/);
    const root = makeEl("div");
    root.className = "plotato-embed";
    root.setAttribute("id", rootMatch[1]);
    if (styleMatch) {
      const st = makeEl("style");
      st.textContent = styleMatch[1];
      root.appendChild(st);
    }
    const stage = makeEl("div");
    stage.setAttribute("data-mp-stage", "1");
    const svg = makeEl("svg");
    svg.setAttribute("data-mp-svg", "1");
    const defs = makeEl("defs");
    const cp = makeEl("clipPath"); cp.setAttribute("id", "scoped-clip-0");
    defs.appendChild(cp);
    svg.appendChild(defs);
    const g3 = makeEl("g");
    g3.setAttribute("data-mp-3d-svg", "0");
    g3.setAttribute("clip-path", "url(#scoped-clip-0)");
    svg.appendChild(g3);
    stage.appendChild(svg);
    root.appendChild(stage);
    const dataEl = makeEl("script");
    dataEl.setAttribute("type", "application/json");
    dataEl.setAttribute("id", jsonMatch[1]);
    dataEl.textContent = jsonMatch[2];
    root.appendChild(dataEl);
    parent.appendChild(root);
  }

  function makeEl(tag) {
    const listeners = new Map(), attrs = new Map(), children = [];
    let _innerHTML = "";
    const el = {
      tagName: tag.toUpperCase(), className: "", id: "", textContent: "", dataset: {}, style: {}, children,
      namespaceURI: "http://www.w3.org/2000/svg",
      get innerHTML() { return _innerHTML; },
      set innerHTML(v) {
        _innerHTML = v;
        children.length = 0;
        if (v && v.includes("plotato-embed")) parseEmbedHtml(v, el);
      },
      setAttribute(k, v) { attrs.set(k, String(v)); if (k === "id") el.id = String(v); },
      getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
      removeAttribute(k) { attrs.delete(k); },
      appendChild(c) { children.push(c); c.parentNode = el; return c; },
      removeChild(c) { const i = children.indexOf(c); if (i >= 0) children.splice(i, 1); },
      addEventListener(ev, fn) { if (!listeners.has(ev)) listeners.set(ev, []); listeners.get(ev).push(fn); },
      removeEventListener(ev, fn) { const l = listeners.get(ev) || []; const i = l.indexOf(fn); if (i >= 0) l.splice(i, 1); },
      dispatchEvent(ev) { for (const fn of (listeners.get(ev.type) || [])) fn(ev); if (ev.bubbles && el.parentNode) el.parentNode.dispatchEvent(ev); },
      getBoundingClientRect() { return { left: 0, top: 0, width: 400, height: 300 }; },
      contains(o) { return o === el || children.some(c => c.contains(o)); },
      querySelector(sel) { return el.querySelectorAll(sel)[0] || null; },
      querySelectorAll(sel) {
        const out = [];
        function match(node) {
          if (sel === "*") return true;
          if (sel === "[id]") return node.getAttribute("id") !== null;
          if (sel === "style") return node.tagName === "STYLE";
          if (sel === "script") return node.tagName === "SCRIPT";
          if (sel === ".plotato-embed") return (node.className || "").split(/\s+/).includes("plotato-embed");
          if (sel === 'script[type="application/json"]') return node.tagName === "SCRIPT" && node.getAttribute("type") === "application/json";
          if (sel.startsWith("svg[")) return node.tagName === "SVG";
          if (sel.startsWith("canvas[")) return node.tagName === "CANVAS";
          if (sel.startsWith("[") && sel.endsWith("]")) {
            const inner = sel.slice(1, -1), eq = inner.indexOf("=");
            if (eq >= 0) return node.getAttribute(inner.slice(0, eq)) === inner.slice(eq + 1).replace(/^"|"$/g, "");
            return node.getAttribute(inner) !== null;
          }
          return false;
        }
        function walk(n) { for (const c of n.children) { if (match(c)) out.push(c); walk(c); } }
        walk(el);
        return out;
      },
      getContext() {
        if (!el._ctx) {
          let draws = 0;
          el._ctx = {
            setTransform() {}, clearRect() {}, fillRect() { draws++; }, beginPath() {}, moveTo() {}, lineTo() {},
            closePath() {}, arc() {}, fill() { draws++; }, stroke() { draws++; }, fillText() { draws++; },
            save() {}, restore() {}, translate() {}, rotate() {},
            get _draws() { return draws; },
            resetCount() { draws = 0; }
          };
        }
        return el._ctx;
      }
    };
    return el;
  }

  const document = {
    getElementById() { return null; }, // Force verification that views NEVER rely on global getElementById!
    createElement: makeEl,
    createElementNS: (_, t) => makeEl(t),
    addEventListener(ev, fn) { if (ev === "keydown") docKeyListeners.add(fn); },
    removeEventListener(ev, fn) { if (ev === "keydown") docKeyListeners.delete(fn); }
  };
  return { makeEl, document };
}

const docKeyListeners = new Set();
const { makeEl, document } = makeDOM(docKeyListeners);
const rafQueue = new Map();
let rafNextId = 1;
let cancelledCount = 0;

class MockCE { constructor(t, o) { this.type = t; this.detail = o && o.detail; this.bubbles = !!(o && o.bubbles); } }
const sandbox = {
  window: { devicePixelRatio: 1 },
  document,
  CustomEvent: MockCE,
  requestAnimationFrame(cb) { const id = rafNextId++; rafQueue.set(id, cb); return id; },
  cancelAnimationFrame(id) { if (rafQueue.delete(id)) cancelledCount++; },
  Math, Number, String, Array, Map, Set, Object, JSON, Date, parseInt, parseFloat, isNaN, console
};
sandbox.globalThis = sandbox;
vm.runInNewContext(esmCode, sandbox);
const { render } = sandbox.__renderedModule;

function makeModel(html) {
  const state = { html };
  const handlers = new Map();
  return {
    get: k => state[k],
    set: (k, v) => { state[k] = v; },
    save_changes() {},
    on(ev, fn) { if (!handlers.has(ev)) handlers.set(ev, new Set()); handlers.get(ev).add(fn); },
    off(ev, fn) { if (handlers.has(ev)) handlers.get(ev).delete(fn); },
    pushHtml(next) { state.html = next; for (const fn of (handlers.get("change:html") || [])) fn(); }
  };
}

// 1. Dual mount into TWO separate DOM elements
const model = makeModel(htmlSnippet);
const el1 = makeEl("div");
const el2 = makeEl("div");
const cleanup1 = render({ model, el: el1 });
const cleanup2 = render({ model, el: el2 });

const c1 = el1.querySelectorAll('canvas[data-mp-3d-canvas="0"]');
const c2 = el2.querySelectorAll('canvas[data-mp-3d-canvas="0"]');
const id1 = el1.querySelector(".plotato-embed").getAttribute("id");
const id2 = el2.querySelector(".plotato-embed").getAttribute("id");

// 2. Fix 8: Wheel + immediate HUD reset BEFORE RAF fires -> 0 draws after flushing any remaining RAFs
const canvas1 = c1[0];
const resetBtn1 = el1.querySelector('[data-mp-3d-reset="0"]');
const svg3d1 = el1.querySelector('[data-mp-3d-svg="0"]');
canvas1.dispatchEvent({ type: "wheel", deltaY: -100, preventDefault() {} });
resetBtn1.dispatchEvent({ type: "click", stopPropagation() {} });
// Flush any surviving RAF callbacks (should be 0, and even if one ran it must be guarded)
for (const cb of Array.from(rafQueue.values())) cb();
const drawsAfterCancel = canvas1._ctx ? canvas1._ctx._draws : 0;
const activeAfterReset = canvas1.dataset.mp3dActive;
const svgDisplayAfterReset = svg3d1.style.display;

// 3. Five HTML updates then unmount both views -> ZERO leaked document keydown listeners!
for (let k = 0; k < 5; k++) model.pushHtml(htmlSnippet);
const listenersBeforeUnmount = docKeyListeners.size;
cleanup1();
cleanup2();
const listenersAfterUnmount = docKeyListeners.size;

console.log(JSON.stringify({
  c1Count: c1.length,
  c2Count: c2.length,
  idsDistinct: id1 !== id2,
  cancelledCount,
  drawsAfterCancel,
  activeAfterReset,
  svgDisplayAfterReset,
  listenersBeforeUnmount,
  listenersAfterUnmount
}));
"""
    with tempfile.TemporaryDirectory() as tmp:
        esm_path = Path(tmp) / "widget_esm.js"
        html_path = Path(tmp) / "widget.html"
        esm_path.write_text(esm_src, encoding="utf-8")
        html_path.write_text(widget_html, encoding="utf-8")
        proc = subprocess.run(
            ["node", "-e", test_js, str(esm_path), str(html_path)],
            capture_output=True,
            text=True,
            check=True,
        )
    out = json.loads(proc.stdout)
    assert out["c1Count"] == 1
    assert out["c2Count"] == 1
    assert out["idsDistinct"] is True
    assert out["cancelledCount"] >= 1
    assert out["drawsAfterCancel"] == 0
    assert out["activeAfterReset"] == "0"
    assert out["svgDisplayAfterReset"] == ""
    assert out["listenersBeforeUnmount"] == 2  # exactly 1 per live view after 5 updates
    assert out["listenersAfterUnmount"] == 0  # zero leaks after unmount!


def test_audit7_playback_repeat_false_loops_and_save_animation_preserves_config(
    tmp_path: Path,
) -> None:
    frames = [
        np.full((12, 12, 4), [20 * i, 100, 180, 255], dtype=np.uint8) for i in range(3)
    ]

    # 1. repeat=False -> plays once (APNG num_plays=1, GIF has no NETSCAPE2.0 extension)
    anim_once = Animation(frames, fps=10, repeat=False)
    apng_once = tmp_path / "once.apng"
    gif_once = tmp_path / "once.gif"
    anim_once.save(apng_once)
    anim_once.save(gif_once)
    with Image.open(apng_once) as im:
        assert im.info.get("loop") == 1
    assert b"NETSCAPE2.0" not in gif_once.read_bytes()

    # 2. save_animation preserves configured fps=7 and loops=4 when wrapper args are omitted
    anim_cfg = Animation(frames, fps=7, loops=4)
    apng_cfg = tmp_path / "cfg.apng"
    gif_cfg = tmp_path / "cfg.gif"
    save_animation(anim_cfg, apng_cfg)
    save_animation(anim_cfg, gif_cfg)
    with Image.open(apng_cfg) as im:
        assert im.info.get("loop") == 4
        assert im.info.get("duration") == pytest.approx(1000.0 / 7.0, rel=1e-2)
    with Image.open(gif_cfg) as im:
        # GIF NETSCAPE2.0 repeat count = 3 additional repeats -> 4 total plays
        assert im.info.get("loop") == 3
        assert im.info.get("duration") == 140  # round(100/7) = 14 cs = 140 ms


def test_audit9_and_audit10_css_validation_apng_rational_delay_and_callback_isolation() -> (
    None
):
    import io

    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    ax.plot([0, 1], [0, 1])

    # Fix 9: Reject unsafe CSS dimension strings
    for bad in (
        '100px" onclick="alert(1)',
        "100px;background:url(evil)",
        "<script>alert(1)</script>",
        -10,
        True,
    ):
        with pytest.raises(ValueError, match="Invalid CSS"):
            render_widget_html(fig, width=bad)  # type: ignore[arg-type]

    # Fix 10a: Accurate rational APNG frame delays (0.01 fps = 100s, 29.97 fps, out-of-range error)
    frames = [np.full((8, 8, 4), [10, 20, 30, 255], dtype=np.uint8) for _ in range(2)]
    raw_slow = Animation(frames, fps=0.01).to_apng_bytes()
    with Image.open(io.BytesIO(raw_slow)) as im:
        assert im.info.get("duration") == pytest.approx(100_000.0, rel=1e-4)

    raw_ntsc = Animation(frames, fps=29.97).to_apng_bytes()
    with Image.open(io.BytesIO(raw_ntsc)) as im:
        assert im.info.get("duration") == pytest.approx(1000.0 / 29.97, rel=1e-4)

    with pytest.raises(ValueError, match="representable range"):
        Animation(frames, fps=1e-7).to_apng_bytes()

    # Fix 10b: Failing widget callback is isolated so subsequent callbacks still execute
    hw = HeadlessPlotatoWidget(fig)
    seen: list[str] = []

    def bad_cb(_ev):
        raise RuntimeError("boom")

    def good_cb(_ev):
        seen.append("ran")

    hw.on_click(bad_cb)
    hw.on_click(good_cb)
    with pytest.warns(RuntimeWarning, match="boom"):
        hw.dispatch_event("plotato:click", {"axes_id": 0, "x": 0.5, "y": 0.5})
    assert seen == ["ran"]


def test_audit_dual_view_alternating_clicks_fire_all_four_callbacks(
    tmp_path: Path,
) -> None:
    """Two views of the same widget alternating clicks A, B, A, B must fire 4 callbacks."""
    import types
    import traitlets

    class _FakeBase(traitlets.HasTraits):
        def set_state(self, sync_data: dict) -> None:
            for k, v in sync_data.items():
                if self.has_trait(k):
                    setattr(self, k, v)

    fake_anywidget = types.SimpleNamespace(AnyWidget=_FakeBase)
    from plotato.widget import _build_anywidget_class

    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    ax.plot([0.0, 1.0], [0.0, 1.0])

    LiveCls = _build_anywidget_class(fake_anywidget, traitlets)
    w = LiveCls(fig)
    clicks: list[dict] = []
    w.on_click(lambda ev: clicks.append(dict(ev)))

    # 1. Verify (view, seq) deduplication even if two views emitted colliding local seqs 1,1,2,2
    detail = {"axes_id": 0, "x": 0.5, "y": 0.5}
    for view_id, seq in [("pv1", 1), ("pv2", 1), ("pv1", 2), ("pv2", 2)]:
        w.set_state(
            {
                "click_event": detail,
                "_event": {
                    "view": view_id,
                    "seq": seq,
                    "type": "click",
                    "detail": detail,
                },
            }
        )
    assert len(clicks) == 4

    # Duplicate delivery of the exact same (view, seq) is still suppressed
    w.set_state(
        {
            "click_event": detail,
            "_event": {"view": "pv2", "seq": 2, "type": "click", "detail": detail},
        }
    )
    assert len(clicks) == 4

    # 2. Verify the actual ESM emits globally monotonic seq AND distinct per-view IDs
    # when two views alternate A, B, A, B!
    assert shutil.which("node") is not None
    esm_file = tmp_path / "widget_esm.mjs"
    esm_file.write_text(w._esm, encoding="utf-8")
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
    dispatch(t, detail) {{
      for (const fn of (listeners.get(t) || [])) fn({{ detail }});
    }},
  }};
}}
globalThis.document = {{ createElement: () => makeEl() }};
globalThis.window = {{}};
const events = [];
const state = {{ html: "" }};
const model = {{
  get: (k) => state[k],
  set: (k, v) => {{ state[k] = v; }},
  save_changes: () => {{ events.push(state._event); }},
  on: () => {{}},
  off: () => {{}},
}};
const elA = makeEl();
const elB = makeEl();
const cleanA = render({{ model, el: elA }});
const cleanB = render({{ model, el: elB }});
const cA = elA.children[0];
const cB = elB.children[0];
const d = {{ axes_id: 0, x: 0.5, y: 0.5 }};
cA.dispatch("plotato:click", d);
cB.dispatch("plotato:click", d);
cA.dispatch("plotato:click", d);
cB.dispatch("plotato:click", d);
cleanA();
cleanB();
console.log(JSON.stringify(events));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", runner],
        capture_output=True,
        text=True,
        check=True,
    )
    emitted = json.loads(proc.stdout)
    assert len(emitted) == 4
    assert len({e["seq"] for e in emitted}) == 4
    assert emitted[0]["view"] != emitted[1]["view"]
    assert emitted[0]["view"] == emitted[2]["view"]
    assert emitted[1]["view"] == emitted[3]["view"]

    clicks.clear()
    for ev in emitted:
        w.set_state({"click_event": ev["detail"], "_event": ev})
    assert len(clicks) == 4
