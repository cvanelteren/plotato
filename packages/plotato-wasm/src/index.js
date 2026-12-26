/**
 * @plotato/wasm client-side interactive engine wrapper.
 *
 * Provides `PlotatoCanvas` and `mountPlotato(container, spec, callbacks, options)`
 * over Plotato's pure-Rust WebAssembly engine (RFC 6902 patches, Datashader RGBA
 * aggregation, bidirectional brushing, viewport zoom/pan, and Geo/Taylor/3D controls).
 */

function toFloat64Array(input) {
  if (input instanceof Float64Array) return input;
  return Float64Array.from(input);
}

function normalizeSpecJson(spec) {
  if (typeof spec === "string") return spec;
  if (spec && typeof spec === "object") return JSON.stringify(spec);
  throw new TypeError("Plotato spec must be a JSON string or FigureSpec object");
}

function normalizePatchJson(patch) {
  if (typeof patch === "string") return patch;
  if (Array.isArray(patch)) return JSON.stringify(patch);
  throw new TypeError("RFC 6902 patch must be a JSON string or array of patch operations");
}

function parseJsonResult(raw) {
  if (typeof raw === "string") return JSON.parse(raw);
  return raw;
}

/**
 * Convert an RGBA8 buffer from `datashade_scatter` into an `ImageData` (in browsers)
 * or an `ImageData`-compatible object (in headless Node environments).
 */
export function datashadeToImageData(rgba, width, height) {
  const expected = width * height * 4;
  if (rgba.length !== expected) {
    throw new RangeError(
      `RGBA buffer length (${rgba.length}) does not match ${width}x${height}x4 (${expected})`
    );
  }
  const clamped =
    rgba instanceof Uint8ClampedArray
      ? rgba
      : new Uint8ClampedArray(rgba.buffer, rgba.byteOffset, rgba.byteLength);
  if (typeof ImageData === "function") {
    return new ImageData(clamped, width, height);
  }
  return { data: clamped, width, height };
}

/**
 * Dynamically load compiled `wasm-bindgen` bindings from `modulePath` (defaults to `../pkg/plotato_wasm.js`).
 */
export async function loadWasmBindings(modulePath = "../pkg/plotato_wasm.js") {
  const mod = await import(modulePath);
  if (typeof mod.default === "function") {
    await mod.default();
  }
  return mod;
}

export class PlotatoCanvas {
  constructor(container, spec, bindings, callbacks = {}, options = {}) {
    if (!container || typeof container !== "object") {
      throw new TypeError("PlotatoCanvas requires a valid DOM container element");
    }
    if (!bindings || typeof bindings.PlotatoFigure !== "function") {
      throw new TypeError("PlotatoCanvas requires loaded Plotato WASM bindings with PlotatoFigure");
    }

    this.container = container;
    this.bindings = bindings;
    this._renderMode = options.renderMode === "embed" ? "embed" : "svg";
    this._interactiveDom = options.interactiveDom !== false;
    this._dragMode = options.dragMode === "pan" ? "pan" : "brush";
    this._callbacks = { ...callbacks };
    this._disposers = [];
    this._disposed = false;
    this._lastSvg = "";
    this._figureSizePt = { width: 1, height: 1 };

    const specJson = normalizeSpecJson(spec);
    this.figure = new bindings.PlotatoFigure(specJson);
    if (options.linkedBrush) {
      this.figure.set_linked_brush(true);
    }

    this._syncFigureCallbacks();
    this._refreshSizeFromLayout();
    this.render();
    if (this._interactiveDom) {
      this._attachDomListeners();
    }
  }

  _assertAlive() {
    if (this._disposed) {
      throw new Error("PlotatoCanvas has already been disposed");
    }
  }

  _syncFigureCallbacks() {
    if (typeof this.figure.onBrush === "function") {
      this.figure.onBrush(this._callbacks.onBrush ?? null);
    }
    if (typeof this.figure.onHover === "function") {
      this.figure.onHover(this._callbacks.onHover ?? null);
    }
    if (typeof this.figure.onClick === "function") {
      this.figure.onClick(this._callbacks.onClick ?? null);
    }
    if (typeof this.figure.onViewportChange === "function") {
      this.figure.onViewportChange(this._callbacks.onViewportChange ?? null);
    }
  }

  _refreshSizeFromLayout() {
    try {
      const layout = this.getLayout();
      if (
        layout &&
        typeof layout.figure_width_pt === "number" &&
        typeof layout.figure_height_pt === "number" &&
        layout.figure_width_pt > 0 &&
        layout.figure_height_pt > 0
      ) {
        this._figureSizePt = {
          width: layout.figure_width_pt,
          height: layout.figure_height_pt,
        };
      }
    } catch (_) {
      // Keep previous fallback size if layout JSON is unavailable.
    }
  }

  _writeMarkup(markup) {
    this.container.innerHTML = markup;
    if (this._renderMode === "embed" && typeof globalThis.window !== "undefined") {
      const init = globalThis.window.__plotatoInitEmbed;
      if (typeof init === "function" && typeof this.container.querySelector === "function") {
        const root = this.container.querySelector(".plotato-embed");
        if (root) {
          const disposeEmbed = init(root);
          if (typeof disposeEmbed === "function") {
            this._disposers.push(disposeEmbed);
          }
        }
      }
    }
  }

  _clientToSvgPt(clientX, clientY) {
    const target =
      (typeof this.container.querySelector === "function" && this.container.querySelector("svg")) ||
      this.container;
    const rect =
      target && typeof target.getBoundingClientRect === "function"
        ? target.getBoundingClientRect()
        : { left: 0, top: 0, width: this._figureSizePt.width, height: this._figureSizePt.height };
    const w = Math.max(1, rect.width || this._figureSizePt.width);
    const h = Math.max(1, rect.height || this._figureSizePt.height);
    return {
      x: ((clientX - rect.left) / w) * this._figureSizePt.width,
      y: ((clientY - rect.top) / h) * this._figureSizePt.height,
    };
  }

  _attachDomListeners() {
    if (
      typeof this.container.addEventListener !== "function" ||
      typeof this.container.removeEventListener !== "function"
    ) {
      return;
    }

    let dragStart = null;

    const onPointerDown = (ev) => {
      if (this._disposed) return;
      if (ev.pointerType === "mouse" && ev.button !== 0) return;
      const pt = this._clientToSvgPt(ev.clientX, ev.clientY);
      const hit = this.hitTest(pt.x, pt.y);
      dragStart = {
        x: pt.x,
        y: pt.y,
        axesId: hit ? hit.axes_id : 0,
        shiftKey: !!ev.shiftKey,
        moved: false,
      };
    };

    const onPointerMove = (ev) => {
      if (this._disposed) return;
      const pt = this._clientToSvgPt(ev.clientX, ev.clientY);
      if (dragStart) {
        if (Math.hypot(pt.x - dragStart.x, pt.y - dragStart.y) >= 3) {
          dragStart.moved = true;
        }
        return;
      }
      this.hover(pt.x, pt.y);
    };

    const onPointerUp = (ev) => {
      if (this._disposed || !dragStart) return;
      const start = dragStart;
      dragStart = null;
      const pt = this._clientToSvgPt(ev.clientX, ev.clientY);
      if (!start.moved) {
        this.click(pt.x, pt.y);
        return;
      }
      const useBrush = this._dragMode === "brush" || start.shiftKey;
      if (useBrush) {
        this.selectBox(start.x, start.y, pt.x, pt.y);
      } else {
        this.pan(start.axesId, pt.x - start.x, pt.y - start.y);
      }
    };

    const onWheel = (ev) => {
      if (this._disposed) return;
      const pt = this._clientToSvgPt(ev.clientX, ev.clientY);
      const hit = this.hitTest(pt.x, pt.y);
      if (!hit) return;
      if (typeof ev.preventDefault === "function") ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.15 : 1 / 1.15;
      this.zoom(hit.axes_id, factor, pt.x, pt.y);
    };

    const onDblClick = () => {
      if (this._disposed) return;
      this.clearSelection();
      this.resetViewport();
    };

    const bindings = [
      ["pointerdown", onPointerDown, false],
      ["pointermove", onPointerMove, false],
      ["pointerup", onPointerUp, false],
      ["wheel", onWheel, { passive: false }],
      ["dblclick", onDblClick, false],
    ];
    for (const [type, fn, opts] of bindings) {
      this.container.addEventListener(type, fn, opts);
      this._disposers.push(() => this.container.removeEventListener(type, fn, opts));
    }
  }

  /** Render the current figure state into the mounted container. */
  render() {
    this._assertAlive();
    if (this._renderMode === "embed") {
      const html = this.figure.render_embed_html();
      this._writeMarkup(html);
      return html;
    }
    const svg = this.figure.render_svg();
    this._lastSvg = svg;
    this._writeMarkup(svg);
    return svg;
  }

  /** Apply an RFC 6902 JSON Patch document incrementally and update the rendered container. */
  applyPatch(patch) {
    this._assertAlive();
    const patchJson = normalizePatchJson(patch);
    let update;
    if (typeof this.figure.apply_patch_detailed === "function") {
      update = parseJsonResult(this.figure.apply_patch_detailed(patchJson));
    } else {
      const svg = this.figure.apply_patch(patchJson);
      update = {
        svg,
        patch_count: Array.isArray(patch) ? patch.length : 1,
        figure_width_pt: this._figureSizePt.width,
        figure_height_pt: this._figureSizePt.height,
      };
    }
    this._lastSvg = update.svg;
    if (update.figure_width_pt > 0 && update.figure_height_pt > 0) {
      this._figureSizePt = {
        width: update.figure_width_pt,
        height: update.figure_height_pt,
      };
    }
    if (this._renderMode === "embed") {
      this._writeMarkup(this.figure.render_embed_html());
    } else {
      this._writeMarkup(update.svg);
    }
    return update;
  }

  /** Run client-side Datashader 2D density binning into an RGBA8 buffer. */
  datashadeScatter(xs, ys, width, height, colormap = "viridis", options) {
    this._assertAlive();
    const fx = toFloat64Array(xs);
    const fy = toFloat64Array(ys);
    let raw;
    if (options && typeof this.bindings.datashade_scatter_with_options === "function") {
      raw = this.bindings.datashade_scatter_with_options(
        fx,
        fy,
        width,
        height,
        colormap,
        JSON.stringify(options)
      );
    } else {
      raw = this.bindings.datashade_scatter(fx, fy, width, height, colormap);
    }
    const rgba =
      raw instanceof Uint8ClampedArray
        ? raw
        : new Uint8ClampedArray(raw.buffer, raw.byteOffset, raw.byteLength);
    return {
      rgba,
      width,
      height,
      colormap,
      toImageData: () => datashadeToImageData(rgba, width, height),
    };
  }

  /** Run Datashader binning and paint the resulting RGBA buffer directly onto a `<canvas>`. */
  blitDatashadeToCanvas(canvas, xs, ys, colormap = "viridis", options) {
    this._assertAlive();
    const width = Math.max(1, Math.round(canvas.width || 256));
    const height = Math.max(1, Math.round(canvas.height || 256));
    const result = this.datashadeScatter(xs, ys, width, height, colormap, options);
    const ctx = canvas.getContext("2d");
    if (ctx && typeof ctx.putImageData === "function") {
      ctx.putImageData(result.toImageData(), 0, 0);
    }
    return result;
  }

  /** Hit-test SVG coordinates `(x, y)` without firing hover/click callbacks. */
  hitTest(x, y, maxDistPt) {
    this._assertAlive();
    const raw =
      typeof maxDistPt === "number" && typeof this.figure.hit_test_with_radius === "function"
        ? this.figure.hit_test_with_radius(x, y, maxDistPt)
        : this.figure.hit_test(x, y);
    return parseJsonResult(raw);
  }

  /** Hit-test `(x, y)` and notify `onHover`. */
  hover(x, y) {
    this._assertAlive();
    return parseJsonResult(this.figure.hover(x, y));
  }

  /** Hit-test `(x, y)` and notify `onClick`. */
  click(x, y) {
    this._assertAlive();
    return parseJsonResult(this.figure.click(x, y));
  }

  /** Perform rectangular brush selection in SVG point coordinates and notify `onBrush`. */
  selectBox(x0, y0, x1, y1) {
    this._assertAlive();
    return parseJsonResult(this.figure.select_box(x0, y0, x1, y1));
  }

  /** Perform rectangular brush selection in data coordinates on `axesId` and notify `onBrush`. */
  selectBoxData(axesId, xmin, xmax, ymin, ymax) {
    this._assertAlive();
    return parseJsonResult(this.figure.select_box_data(axesId, xmin, xmax, ymin, ymax));
  }

  /** Clear active brush selection and notify `onBrush`. */
  clearSelection() {
    this._assertAlive();
    return parseJsonResult(this.figure.clear_selection());
  }

  /** Enable or disable linked cross-panel brushing. */
  setLinkedBrush(enabled) {
    this._assertAlive();
    this.figure.set_linked_brush(!!enabled);
  }

  /** Set the visible data viewport for `axesId`, update DOM, and notify `onViewportChange`. */
  setViewport(axesId, xMin, xMax, yMin, yMax) {
    this._assertAlive();
    const ev = parseJsonResult(this.figure.set_viewport(axesId, xMin, xMax, yMin, yMax));
    if (ev && typeof ev.svg === "string") {
      this._lastSvg = ev.svg;
      this._writeMarkup(this._renderMode === "embed" ? this.figure.render_embed_html() : ev.svg);
    }
    return ev;
  }

  /** Zoom `axesId` around `(cx, cy)` in SVG points, update DOM, and notify `onViewportChange`. */
  zoom(axesId, factor, cx, cy) {
    this._assertAlive();
    const ev = parseJsonResult(this.figure.zoom(axesId, factor, cx, cy));
    if (ev && typeof ev.svg === "string") {
      this._lastSvg = ev.svg;
      this._writeMarkup(this._renderMode === "embed" ? this.figure.render_embed_html() : ev.svg);
    }
    return ev;
  }

  /** Pan `axesId` by `(dx, dy)` in SVG points, update DOM, and notify `onViewportChange`. */
  pan(axesId, dx, dy) {
    this._assertAlive();
    const ev = parseJsonResult(this.figure.pan(axesId, dx, dy));
    if (ev && typeof ev.svg === "string") {
      this._lastSvg = ev.svg;
      this._writeMarkup(this._renderMode === "embed" ? this.figure.render_embed_html() : ev.svg);
    }
    return ev;
  }

  /** Reset viewport and 3D camera for `axesId` (or all axes when omitted) and update DOM. */
  resetViewport(axesId) {
    this._assertAlive();
    const events = parseJsonResult(this.figure.reset_viewport(axesId ?? null));
    if (Array.isArray(events) && events.length > 0 && typeof events[0].svg === "string") {
      this._lastSvg = events[0].svg;
      this._writeMarkup(
        this._renderMode === "embed" ? this.figure.render_embed_html() : events[0].svg
      );
    }
    return events;
  }

  /** Orbit a 3D or Globe3D camera on `axesId`, update DOM, and notify `onViewportChange`. */
  orbit3D(axesId, elevDeg, azimDeg, distance) {
    this._assertAlive();
    const ev = parseJsonResult(this.figure.orbit_3d(axesId, elevDeg, azimDeg, distance ?? null));
    if (ev && typeof ev.svg === "string") {
      this._lastSvg = ev.svg;
      this._writeMarkup(this._renderMode === "embed" ? this.figure.render_embed_html() : ev.svg);
    }
    return ev;
  }

  /** Inverse-project an SVG coordinate on a Geo axes to `{ lon, lat } | null`. */
  unprojectGeo(axesId, x, y) {
    this._assertAlive();
    return parseJsonResult(this.figure.unproject_geo(axesId, x, y));
  }

  /** Compute Taylor diagram correlation, standard deviation, and RMSD readout at `(x, y)`. */
  taylorReadout(axesId, x, y) {
    this._assertAlive();
    return parseJsonResult(this.figure.taylor_readout(axesId, x, y));
  }

  /** Update registered interaction callbacks. */
  setCallbacks(callbacks = {}) {
    this._assertAlive();
    this._callbacks = { ...this._callbacks, ...callbacks };
    this._syncFigureCallbacks();
  }

  /** Return the current figure specification as a parsed object. */
  getSpec() {
    this._assertAlive();
    return JSON.parse(this.figure.to_json());
  }

  /** Return the current figure specification as a JSON string. */
  getSpecJson() {
    this._assertAlive();
    return this.figure.to_json();
  }

  /** Return the current solved layout metadata. */
  getLayout() {
    this._assertAlive();
    return JSON.parse(this.figure.layout_json());
  }

  /** Return the most recently rendered SVG string. */
  getSvg() {
    this._assertAlive();
    return this._lastSvg || this.figure.render_svg();
  }

  /** Render the current figure as a self-contained adaptive interactive HTML embed fragment. */
  renderEmbedHtml() {
    this._assertAlive();
    return this.figure.render_embed_html();
  }

  /** Render the current figure as a standalone HTML5 interactive document. */
  renderInteractiveHtml() {
    this._assertAlive();
    return this.figure.render_interactive_html();
  }

  /** Release DOM listeners and free the underlying WebAssembly figure handle. */
  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    for (const fn of this._disposers) {
      try {
        fn();
      } catch (_) {
        // Ignore cleanup errors from detached containers.
      }
    }
    this._disposers.length = 0;
    try {
      this.figure.onBrush(null);
      this.figure.onHover(null);
      this.figure.onClick(null);
      this.figure.onViewportChange(null);
    } catch (_) {}
    if (typeof this.figure.free === "function") {
      this.figure.free();
    }
  }
}

/**
 * Mount a Plotato interactive figure into a DOM element (or CSS selector) using `@plotato/wasm`.
 */
export async function mountPlotato(container, spec, callbacks = {}, options = {}) {
  let target = container;
  if (typeof container === "string") {
    if (typeof document === "undefined") {
      throw new Error("CSS selector containers require a browser DOM environment");
    }
    target = document.querySelector(container);
    if (!target) {
      throw new Error(`Plotato mount container not found: ${container}`);
    }
  }
  const wasm = options.wasm ?? (await loadWasmBindings());
  const { wasm: _ignored, ...canvasOptions } = options;
  return new PlotatoCanvas(target, spec, wasm, callbacks, canvasOptions);
}
