import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import { pathToFileURL } from "node:url";

import { PlotatoCanvas, datashadeToImageData, mountPlotato } from "../src/index.js";

function createMockContainer() {
  const listeners = new Map();
  return {
    innerHTML: "",
    listeners,
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      listeners.get(type)?.delete(fn);
    },
    emit(type, event) {
      for (const fn of listeners.get(type) ?? []) {
        fn(event);
      }
    },
    getBoundingClientRect() {
      return { left: 0, top: 0, width: 400, height: 300 };
    },
  };
}

function createMockBindings() {
  class MockPlotatoFigure {
    constructor(specJson) {
      this.spec = JSON.parse(specJson);
      this.linked = false;
      this.callbacks = { brush: null, hover: null, click: null, viewport: null };
      this.freed = false;
    }

    to_json() {
      return JSON.stringify(this.spec);
    }

    layout_json() {
      return JSON.stringify({
        figure_width_pt: 400,
        figure_height_pt: 300,
        axes: [{ axes_id: 0, plot_box: { x: 40, y: 20, width: 320, height: 240 } }],
      });
    }

    render_svg() {
      const title = this.spec.suptitle ?? "Untitled";
      return `<svg width="400pt" height="300pt"><text>${title}</text></svg>`;
    }

    render_embed_html() {
      return `<div class="plotato-embed" data-adaptive="1">${this.render_svg()}</div>`;
    }

    render_interactive_html() {
      return `<!doctype html><html><body>${this.render_embed_html()}</body></html>`;
    }

    apply_patch(patchJson) {
      return JSON.parse(this.apply_patch_detailed(patchJson)).svg;
    }

    apply_patch_detailed(patchJson) {
      const ops = JSON.parse(patchJson);
      for (const op of ops) {
        if (op.op === "replace" && op.path === "/suptitle") {
          this.spec.suptitle = op.value;
        }
      }
      return JSON.stringify({
        svg: this.render_svg(),
        patch_count: ops.length,
        figure_width_pt: 400,
        figure_height_pt: 300,
      });
    }

    hit_test(x, y) {
      return JSON.stringify({
        axes_id: 0,
        projection: this.spec.projection ?? "cartesian",
        svg_x: x,
        svg_y: y,
        data_x: (x - 40) / 320,
        data_y: 1 - (y - 20) / 240,
        snapped: true,
        series_idx: 0,
        point_idx: 2,
        geo: this.spec.projection === "geo" ? { lon: -74.0, lat: 40.71 } : undefined,
        taylor:
          this.spec.projection === "taylor"
            ? { std: 1.2, corr: 0.8, theta_deg: 36.87, rmsd: 0.721 }
            : undefined,
      });
    }

    hit_test_with_radius(x, y) {
      return this.hit_test(x, y);
    }

    hover(x, y) {
      const raw = this.hit_test(x, y);
      this.callbacks.hover?.(JSON.parse(raw));
      return raw;
    }

    click(x, y) {
      const raw = this.hit_test(x, y);
      this.callbacks.click?.(JSON.parse(raw));
      return raw;
    }

    select_box(x0, y0, x1, y1) {
      const payload = {
        axes_id: 0,
        mode: "box",
        indices: [1, 2, 3],
        points: [
          { axes_id: 0, series_idx: 0, point_idx: 1, x: 1, y: 2 },
          { axes_id: 0, series_idx: 0, point_idx: 2, x: 2, y: 4 },
          { axes_id: 0, series_idx: 0, point_idx: 3, x: 3, y: 6 },
        ],
        data_bounds: {
          xmin: Math.min(x0, x1),
          xmax: Math.max(x0, x1),
          ymin: Math.min(y0, y1),
          ymax: Math.max(y0, y1),
        },
        linked_axes: this.linked ? [0, 1] : [0],
      };
      this.callbacks.brush?.(payload);
      return JSON.stringify(payload);
    }

    select_box_data(axesId, xmin, xmax, ymin, ymax) {
      return this.select_box(xmin, ymin, xmax, ymax);
    }

    clear_selection() {
      const payload = {
        axes_id: 0,
        mode: "clear",
        indices: [],
        points: [],
        linked_axes: [],
      };
      this.callbacks.brush?.(payload);
      return JSON.stringify(payload);
    }

    set_linked_brush(enabled) {
      this.linked = !!enabled;
    }

    set_viewport(axesId, xMin, xMax, yMin, yMax) {
      const payload = {
        axes_id: axesId,
        xlim: [xMin, xMax],
        ylim: [yMin, yMax],
        reset: false,
        svg: this.render_svg(),
      };
      this.callbacks.viewport?.(payload);
      return JSON.stringify(payload);
    }

    zoom(axesId, factor, cx, cy) {
      return this.set_viewport(axesId, 0.25, 0.75, 0.25, 0.75);
    }

    pan(axesId, dx, dy) {
      return this.set_viewport(axesId, 0.1, 1.1, -0.1, 0.9);
    }

    reset_viewport(axesId) {
      const ev = {
        axes_id: axesId ?? 0,
        xlim: [0, 1],
        ylim: [0, 1],
        reset: true,
        svg: this.render_svg(),
      };
      this.callbacks.viewport?.(ev);
      return JSON.stringify([ev]);
    }

    orbit_3d(axesId, elevDeg, azimDeg, distance) {
      const ev = {
        axes_id: axesId,
        camera: {
          elev_deg: elevDeg,
          azim_deg: azimDeg,
          distance: distance ?? 2.6,
          fov_deg: 35,
          orthographic: false,
        },
        reset: false,
        svg: `<svg width="400pt" height="300pt" data-elev="${elevDeg}" data-azim="${azimDeg}"></svg>`,
      };
      this.callbacks.viewport?.(ev);
      return JSON.stringify(ev);
    }

    unproject_geo() {
      return JSON.stringify({ lon: -74.0, lat: 40.71 });
    }

    taylor_readout() {
      return JSON.stringify({ std: 1.2, corr: 0.8, theta_deg: 36.87, rmsd: 0.721 });
    }

    onBrush(cb) {
      this.callbacks.brush = cb ?? null;
    }

    onHover(cb) {
      this.callbacks.hover = cb ?? null;
    }

    onClick(cb) {
      this.callbacks.click = cb ?? null;
    }

    onViewportChange(cb) {
      this.callbacks.viewport = cb ?? null;
    }

    free() {
      this.freed = true;
    }
  }

  return {
    PlotatoFigure: MockPlotatoFigure,
    datashade_scatter(xs, ys, width, height) {
      const out = new Uint8Array(width * height * 4);
      const n = Math.min(xs.length, ys.length);
      for (let i = 0; i < n; i++) {
        const px = Math.min(width - 1, Math.max(0, Math.floor(xs[i] * width)));
        const py = Math.min(height - 1, Math.max(0, Math.floor((1 - ys[i]) * height)));
        const off = (py * width + px) * 4;
        out[off] = 68;
        out[off + 1] = 1;
        out[off + 2] = 84;
        out[off + 3] = 255;
      }
      return out;
    },
  };
}

test("mountPlotato mounts SVG, applies RFC 6902 patches, and disposes cleanly", async () => {
  const container = createMockContainer();
  const canvas = await mountPlotato(
    container,
    { suptitle: "Initial Figure" },
    {},
    { wasm: createMockBindings() }
  );

  assert.ok(canvas instanceof PlotatoCanvas);
  assert.match(container.innerHTML, /Initial Figure/);

  const update = canvas.applyPatch([
    { op: "replace", path: "/suptitle", value: "Patched Figure" },
  ]);
  assert.equal(update.patch_count, 1);
  assert.match(container.innerHTML, /Patched Figure/);
  assert.equal(canvas.getSpec().suptitle, "Patched Figure");

  canvas.dispose();
  assert.equal(canvas.figure.freed, true);
  assert.throws(() => canvas.render(), /disposed/);
});

test("bidirectional brushing, hover, click, and viewport callbacks fire", async () => {
  const container = createMockContainer();
  const events = { brush: [], hover: [], click: [], viewport: [] };

  const canvas = await mountPlotato(
    container,
    { suptitle: "Interactive" },
    {
      onBrush: (sel) => events.brush.push(sel),
      onHover: (hit) => events.hover.push(hit),
      onClick: (hit) => events.click.push(hit),
      onViewportChange: (ev) => events.viewport.push(ev),
    },
    { wasm: createMockBindings(), linkedBrush: true }
  );

  // DOM hover & click
  container.emit("pointermove", { clientX: 200, clientY: 140, pointerType: "mouse" });
  assert.equal(events.hover.length, 1);
  assert.equal(events.hover[0].point_idx, 2);

  container.emit("pointerdown", { clientX: 200, clientY: 140, pointerType: "mouse", button: 0 });
  container.emit("pointerup", { clientX: 200, clientY: 140, pointerType: "mouse", button: 0 });
  assert.equal(events.click.length, 1);

  // Rectangular brush via pointer drag
  container.emit("pointerdown", { clientX: 80, clientY: 60, pointerType: "mouse", button: 0 });
  container.emit("pointermove", { clientX: 260, clientY: 200, pointerType: "mouse" });
  container.emit("pointerup", { clientX: 260, clientY: 200, pointerType: "mouse", button: 0 });
  assert.equal(events.brush.length, 1);
  assert.deepEqual(events.brush[0].indices, [1, 2, 3]);
  assert.deepEqual(events.brush[0].linked_axes, [0, 1]);

  // Wheel zoom & double-click reset
  container.emit("wheel", { clientX: 200, clientY: 140, deltaY: -120, preventDefault() {} });
  assert.equal(events.viewport.length, 1);
  assert.equal(events.viewport[0].reset, false);

  container.emit("dblclick", {});
  assert.equal(events.brush.at(-1).mode, "clear");
  assert.equal(events.viewport.at(-1).reset, true);

  canvas.dispose();
});

test("datashadeScatter returns RGBA8 buffer and blits to canvas", async () => {
  const container = createMockContainer();
  const canvas = await mountPlotato(
    container,
    { suptitle: "Datashade" },
    {},
    { wasm: createMockBindings(), interactiveDom: false }
  );

  const res = canvas.datashadeScatter([0.1, 0.5, 0.9], [0.2, 0.5, 0.8], 32, 24, "viridis");
  assert.equal(res.rgba.length, 32 * 24 * 4);
  assert.ok(res.rgba instanceof Uint8ClampedArray);
  const imgData = datashadeToImageData(res.rgba, 32, 24);
  assert.equal(imgData.width, 32);
  assert.equal(imgData.height, 24);

  let painted = null;
  const mockHtmlCanvas = {
    width: 16,
    height: 16,
    getContext() {
      return {
        putImageData(data, x, y) {
          painted = { data, x, y };
        },
      };
    },
  };
  canvas.blitDatashadeToCanvas(mockHtmlCanvas, [0.5], [0.5], "viridis");
  assert.ok(painted);
  assert.equal(painted.data.width, 16);
  assert.equal(painted.data.height, 16);

  canvas.dispose();
});

test("Geo, Taylor, and 3D adaptive controls work through PlotatoCanvas", async () => {
  const container = createMockContainer();
  const vpEvents = [];
  const canvas = await mountPlotato(
    container,
    { suptitle: "Multi-Projection", projection: "geo" },
    { onViewportChange: (ev) => vpEvents.push(ev) },
    { wasm: createMockBindings(), interactiveDom: false }
  );

  const coord = canvas.unprojectGeo(0, 200, 140);
  assert.deepEqual(coord, { lon: -74.0, lat: 40.71 });

  const tr = canvas.taylorReadout(0, 200, 140);
  assert.equal(tr.corr, 0.8);
  assert.equal(tr.std, 1.2);

  const orbit = canvas.orbit3D(0, 42, -120, 3.1);
  assert.equal(orbit.camera.elev_deg, 42);
  assert.equal(orbit.camera.azim_deg, -120);
  assert.equal(orbit.camera.distance, 3.1);
  assert.match(container.innerHTML, /data-elev="42"/);
  assert.equal(vpEvents.length, 1);

  canvas.dispose();
});

const realWasmDir = process.env.PLOTATO_WASM_PKG_DIR;
if (realWasmDir) {
  test("real compiled plotato-wasm binary end-to-end integration", async () => {
    const entryUrl = pathToFileURL(path.join(realWasmDir, "plotato_wasm.js")).href;
    const wasm = await import(entryUrl);

    const spec = JSON.parse(wasm.create_subplots_spec_json(1, 1));
    spec.suptitle = "WASM End-to-End";
    spec.axes[0].config.title = "WASM Live";
    spec.axes[0].series.push({
      Scatter: {
        x: [0.0, 1.0, 2.0, 3.0, 4.0],
        y: [0.0, 1.0, 4.0, 9.0, 16.0],
        sizes: [24.0],
        color: { r: 0.17, g: 0.36, b: 0.52, a: 1.0 },
        c_values: null,
        colormap: null,
        vmin: null,
        vmax: null,
        marker: "Circle",
        edgecolor: null,
        edgewidth: 0.5,
        alpha: 1.0,
        label: "Points",
        zorder: 2,
        source_len: null,
        source_indices: null,
      },
    });

    const container = createMockContainer();
    const brushed = [];
    const hovered = [];
    const viewports = [];
    const canvas = await mountPlotato(
      container,
      spec,
      {
        onBrush: (s) => brushed.push(s),
        onHover: (h) => hovered.push(h),
        onViewportChange: (v) => viewports.push(v),
      },
      { wasm, interactiveDom: false }
    );

    assert.ok(container.innerHTML.startsWith("<svg "));
    assert.ok(container.innerHTML.includes("WASM End-to-End"));

    // RFC 6902 incremental patch on real WASM
    const patchRes = canvas.applyPatch([
      { op: "replace", path: "/suptitle", value: "WASM Patched" },
      { op: "add", path: "/axes/0/series/0/Scatter/x/-", value: 5.0 },
      { op: "add", path: "/axes/0/series/0/Scatter/y/-", value: 25.0 },
    ]);
    assert.equal(patchRes.patch_count, 3);
    assert.ok(container.innerHTML.includes("WASM Patched"));

    // Real WASM Datashader
    const ds = canvas.datashadeScatter(
      new Float64Array([0, 1, 2, 3, 4, 5]),
      new Float64Array([0, 1, 4, 9, 16, 25]),
      64,
      48,
      "viridis"
    );
    assert.equal(ds.rgba.length, 64 * 48 * 4);
    assert.ok(ds.rgba.some((v, idx) => idx % 4 === 3 && v > 0));

    // Real WASM bidirectional brush & hover callbacks
    const sel = canvas.selectBoxData(0, 0.5, 3.5, 0.5, 10.0);
    assert.deepEqual(sel.indices, [1, 2, 3]);
    assert.equal(brushed.length, 1);

    const layout = canvas.getLayout();
    const pb = layout.axes[0].plot_box;
    const hit = canvas.hover(pb.x + pb.width * 0.5, pb.y + pb.height * 0.5);
    assert.equal(hit.axes_id, 0);
    assert.equal(hovered.length, 1);

    const vp = canvas.setViewport(0, 1.0, 4.0, 0.0, 20.0);
    assert.deepEqual(vp.xlim, [1.0, 4.0]);
    assert.equal(viewports.length, 1);

    canvas.dispose();
  });
}
