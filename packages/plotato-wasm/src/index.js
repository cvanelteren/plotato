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

const SUPPORTED_EVENTS = new Set([
  "click",
  "hover",
  "hoverOut",
  "dragStart",
  "drag",
  "dragEnd",
  "brush",
  "control",
]);

function isJsonPatchInput(input) {
  if (Array.isArray(input)) return true;
  if (typeof input === "string") {
    return input.trimStart().startsWith("[");
  }
  return false;
}

function sameMark(a, b) {
  return !!(
    a &&
    b &&
    a.axes_id === b.axes_id &&
    a.series_index === b.series_index &&
    a.point_index === b.point_index
  );
}

function nowMs() {
  if (typeof globalThis.performance !== "undefined" && typeof globalThis.performance.now === "function") {
    return globalThis.performance.now();
  }
  return Date.now();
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
    this._listeners = new Map();
    this._hoveredMark = null;
    this._activeTransition = null;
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
    if (typeof this.figure.onControl === "function") {
      this.figure.onControl(this._callbacks.onControl ?? null);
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

  _hasListeners(eventName) {
    const set = this._listeners.get(eventName);
    return !!(set && set.size > 0);
  }

  _hasDragListeners() {
    return (
      this._hasListeners("dragStart") ||
      this._hasListeners("drag") ||
      this._hasListeners("dragEnd")
    );
  }

  _emitEvent(eventName, payload) {
    const set = this._listeners.get(eventName);
    if (!set || set.size === 0) return;
    for (const handler of Array.from(set)) {
      handler(payload);
    }
  }

  _formatMarkEvent(markHit, rawEvent = null) {
    return {
      hit: markHit,
      axesId: markHit.axes_id,
      seriesIndex: markHit.series_index,
      seriesLabel: markHit.series_label ?? null,
      seriesKind: markHit.series_kind,
      pointIndex: markHit.point_index,
      x: markHit.data_x,
      y: markHit.data_y,
      screenX: markHit.screen_x,
      screenY: markHit.screen_y,
      distancePx: markHit.distance_px,
      value: markHit.value ?? null,
      rawEvent,
    };
  }

  _formatHoverOutEvent(prevHit, rawEvent = null) {
    return {
      previousHit: prevHit,
      hit: null,
      axesId: prevHit.axes_id,
      seriesIndex: prevHit.series_index,
      seriesLabel: prevHit.series_label ?? null,
      seriesKind: prevHit.series_kind,
      pointIndex: prevHit.point_index,
      x: prevHit.data_x,
      y: prevHit.data_y,
      screenX: prevHit.screen_x,
      screenY: prevHit.screen_y,
      rawEvent,
    };
  }

  _emitBrushEvent(selection, rawEvent = null) {
    if (!selection || selection.mode !== "box" || !selection.data_bounds) return;
    const b = selection.data_bounds;
    this._emitEvent("brush", {
      axesId: selection.axes_id,
      x0: b.xmin,
      x1: b.xmax,
      y0: b.ymin,
      y1: b.ymax,
      selection,
      rawEvent,
    });
  }

  _attachDomListeners() {
    if (
      typeof this.container.addEventListener !== "function" ||
      typeof this.container.removeEventListener !== "function"
    ) {
      return;
    }

    let dragStart = null;
    let markDrag = null;

    const onPointerDown = (ev) => {
      if (this._disposed) return;
      if (ev.pointerType === "mouse" && ev.button !== 0) return;
      const pt = this._clientToSvgPt(ev.clientX, ev.clientY);
      if (this._hasDragListeners() && !ev.shiftKey) {
        const markHit = this.hitTestMark(pt.x, pt.y);
        if (markHit) {
          const dataCoords = this.screenToData(markHit.axes_id, pt.x, pt.y) ?? [
            markHit.data_x,
            markHit.data_y,
          ];
          markDrag = {
            hit: markHit,
            axesId: markHit.axes_id,
            startX: dataCoords[0],
            startY: dataCoords[1],
            lastX: dataCoords[0],
            lastY: dataCoords[1],
          };
          this._emitEvent("dragStart", {
            hit: markHit,
            axesId: markHit.axes_id,
            seriesIndex: markHit.series_index,
            seriesLabel: markHit.series_label ?? null,
            seriesKind: markHit.series_kind,
            pointIndex: markHit.point_index,
            startX: markDrag.startX,
            startY: markDrag.startY,
            x: markDrag.startX,
            y: markDrag.startY,
            dx: 0,
            dy: 0,
            screenX: pt.x,
            screenY: pt.y,
            rawEvent: ev,
          });
          return;
        }
      }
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
      if (markDrag) {
        const coords = this.screenToData(markDrag.axesId, pt.x, pt.y);
        const curX = coords ? coords[0] : markDrag.lastX;
        const curY = coords ? coords[1] : markDrag.lastY;
        markDrag.lastX = curX;
        markDrag.lastY = curY;
        this._emitEvent("drag", {
          hit: markDrag.hit,
          axesId: markDrag.axesId,
          seriesIndex: markDrag.hit.series_index,
          seriesLabel: markDrag.hit.series_label ?? null,
          seriesKind: markDrag.hit.series_kind,
          pointIndex: markDrag.hit.point_index,
          startX: markDrag.startX,
          startY: markDrag.startY,
          x: curX,
          y: curY,
          dx: curX - markDrag.startX,
          dy: curY - markDrag.startY,
          screenX: pt.x,
          screenY: pt.y,
          rawEvent: ev,
        });
        return;
      }
      if (dragStart) {
        if (Math.hypot(pt.x - dragStart.x, pt.y - dragStart.y) >= 3) {
          dragStart.moved = true;
        }
        return;
      }
      this.hover(pt.x, pt.y);
      if (this._hasListeners("hover") || this._hasListeners("hoverOut")) {
        const markHit = this.hitTestMark(pt.x, pt.y);
        if (markHit) {
          if (this._hoveredMark && !sameMark(this._hoveredMark, markHit)) {
            this._emitEvent("hoverOut", this._formatHoverOutEvent(this._hoveredMark, ev));
          }
          this._hoveredMark = markHit;
          this._emitEvent("hover", this._formatMarkEvent(markHit, ev));
        } else if (this._hoveredMark) {
          const prev = this._hoveredMark;
          this._hoveredMark = null;
          this._emitEvent("hoverOut", this._formatHoverOutEvent(prev, ev));
        }
      }
    };

    const onPointerUp = (ev) => {
      if (this._disposed) return;
      const pt = this._clientToSvgPt(ev.clientX, ev.clientY);
      if (markDrag) {
        const active = markDrag;
        markDrag = null;
        const coords = this.screenToData(active.axesId, pt.x, pt.y);
        const curX = coords ? coords[0] : active.lastX;
        const curY = coords ? coords[1] : active.lastY;
        this._emitEvent("dragEnd", {
          hit: active.hit,
          axesId: active.axesId,
          seriesIndex: active.hit.series_index,
          seriesLabel: active.hit.series_label ?? null,
          seriesKind: active.hit.series_kind,
          pointIndex: active.hit.point_index,
          startX: active.startX,
          startY: active.startY,
          x: curX,
          y: curY,
          dx: curX - active.startX,
          dy: curY - active.startY,
          screenX: pt.x,
          screenY: pt.y,
          rawEvent: ev,
        });
        return;
      }
      if (!dragStart) return;
      const start = dragStart;
      dragStart = null;
      if (!start.moved) {
        this.click(pt.x, pt.y);
        if (this._hasListeners("click")) {
          const markHit = this.hitTestMark(pt.x, pt.y);
          if (markHit) {
            this._emitEvent("click", this._formatMarkEvent(markHit, ev));
          }
        }
        return;
      }
      const useBrush = this._dragMode === "brush" || start.shiftKey;
      if (useBrush) {
        const sel = this._selectBoxInternal(start.x, start.y, pt.x, pt.y, ev);
        void sel;
      } else {
        this.pan(start.axesId, pt.x - start.x, pt.y - start.y);
      }
    };

    const onPointerLeave = (ev) => {
      if (this._disposed) return;
      if (this._hoveredMark) {
        const prev = this._hoveredMark;
        this._hoveredMark = null;
        this._emitEvent("hoverOut", this._formatHoverOutEvent(prev, ev));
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

    const onControlDom = (ev) => {
      if (this._disposed) return;
      const detail = (ev && ev.detail) || {};
      const payload = {
        controlId: detail.control_id,
        value: detail.value,
        state: detail.state || {},
        final: detail.final !== false,
        rawEvent: ev,
      };
      this._emitEvent("control", payload);
      if (typeof this._callbacks.onControl === "function") {
        this._callbacks.onControl(detail);
      }
    };

    const bindings = [
      ["pointerdown", onPointerDown, false],
      ["pointermove", onPointerMove, false],
      ["pointerup", onPointerUp, false],
      ["pointerleave", onPointerLeave, false],
      ["wheel", onWheel, { passive: false }],
      ["dblclick", onDblClick, false],
      ["plotato:control", onControlDom, false],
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
    this.cancelTransition();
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

  /** Ergonomic alias for `applyPatch(patch)`. */
  patch(patch) {
    return this.applyPatch(patch);
  }

  /**
   * Update a declarative interactive control via `ReactiveRuntime`.
   * When `transitionMs > 0`, chains smoothly into a cancellable transition handle.
   */
  setControlValue(
    controlId,
    value,
    { transitionMs, easing, onFrame, onComplete, manual = false } = {}
  ) {
    this._assertAlive();
    if (typeof this.figure.set_control_value !== "function") {
      throw new TypeError("Loaded Plotato WASM bindings do not support set_control_value");
    }
    if (this._activeTransition) {
      this._activeTransition.cancel();
    }
    const raw = this.figure.set_control_value(
      String(controlId),
      JSON.stringify(value),
      typeof transitionMs === "number" ? transitionMs : null,
      typeof easing === "string" ? easing : null
    );
    const update = parseJsonResult(raw);
    if (update && typeof update.svg === "string") {
      this._lastSvg = update.svg;
      if (update.figure_width_pt > 0 && update.figure_height_pt > 0) {
        this._figureSizePt = {
          width: update.figure_width_pt,
          height: update.figure_height_pt,
        };
      }
      if (!update.transitioning) {
        this._writeMarkup(
          this._renderMode === "embed" ? this.figure.render_embed_html() : update.svg
        );
      }
    }
    if (update && update.transitioning) {
      update.transition = this._startTransitionLoop({
        durationMs: typeof transitionMs === "number" ? transitionMs : 0,
        onFrame,
        onComplete,
        manual,
      });
    }
    this._emitEvent("control", {
      controlId: update?.control_id ?? String(controlId),
      value: update?.value ?? value,
      state: update?.state ?? {},
      tier: update?.tier ?? "full_layout_and_rebuild",
      touchedAxes: update?.touched_axes ?? [],
      transitioning: !!update?.transitioning,
      final: true,
      update,
      rawEvent: null,
    });
    return update;
  }

  /** Return the current declarative interactive control values as a plain object. */
  getControlState() {
    this._assertAlive();
    if (typeof this.figure.get_control_state !== "function") {
      return {};
    }
    return parseJsonResult(this.figure.get_control_state()) || {};
  }

  _startTransitionLoop({ durationMs = 450, onFrame, onComplete, manual = false } = {}) {
    let settled = false;
    let cancelled = false;
    let rafId = null;
    let timerId = null;
    let lastFrame = null;
    let resolveFinished;

    const finished = new Promise((resolve) => {
      resolveFinished = resolve;
    });

    const clearScheduled = () => {
      if (rafId !== null && typeof globalThis.cancelAnimationFrame === "function") {
        globalThis.cancelAnimationFrame(rafId);
      }
      if (timerId !== null) {
        clearTimeout(timerId);
      }
      rafId = null;
      timerId = null;
    };

    const runStep = (elapsedMs, fromAutoLoop = false) => {
      if (settled || this._disposed) {
        return lastFrame;
      }
      if (!fromAutoLoop) {
        clearScheduled();
      }
      const frame = parseJsonResult(this.figure.step_transition(elapsedMs));
      lastFrame = frame;
      if (frame && typeof frame.svg === "string") {
        this._lastSvg = frame.svg;
        if (frame.figure_width_pt > 0 && frame.figure_height_pt > 0) {
          this._figureSizePt = {
            width: frame.figure_width_pt,
            height: frame.figure_height_pt,
          };
        }
        this._writeMarkup(
          this._renderMode === "embed" ? this.figure.render_embed_html() : frame.svg
        );
      }
      if (typeof onFrame === "function") {
        onFrame(frame);
      }
      if (frame && frame.done) {
        clearScheduled();
        settled = true;
        if (this._activeTransition === handle) {
          this._activeTransition = null;
        }
        if (typeof onComplete === "function") {
          onComplete(frame);
        }
        resolveFinished(frame);
      }
      return frame;
    };

    const cancel = () => {
      if (settled) return;
      clearScheduled();
      settled = true;
      cancelled = true;
      if (!this._disposed && typeof this.figure.cancel_transition === "function") {
        this.figure.cancel_transition();
      }
      if (this._activeTransition === handle) {
        this._activeTransition = null;
      }
      const cancelFrame = {
        svg: lastFrame?.svg ?? this._lastSvg,
        progress: lastFrame?.progress ?? 0,
        eased_progress: lastFrame?.eased_progress ?? 0,
        done: false,
        cancelled: true,
        state: "cancelled",
        figure_width_pt: this._figureSizePt.width,
        figure_height_pt: this._figureSizePt.height,
      };
      resolveFinished(cancelFrame);
    };

    const handle = {
      cancel,
      step: (elapsedMs) => runStep(elapsedMs, false),
      isActive: () => !settled && !cancelled,
      finished,
    };

    this._activeTransition = handle;

    if (durationMs <= 0) {
      runStep(0, true);
      return handle;
    }

    if (!manual) {
      const startTime = nowMs();
      const scheduleNext = () => {
        if (settled || this._disposed) return;
        if (typeof globalThis.requestAnimationFrame === "function") {
          rafId = globalThis.requestAnimationFrame((ts) => {
            rafId = null;
            const elapsed = Math.max(0, (typeof ts === "number" ? ts : nowMs()) - startTime);
            const frame = runStep(elapsed, true);
            if (!settled && frame && !frame.done) {
              scheduleNext();
            }
          });
        } else {
          timerId = setTimeout(() => {
            timerId = null;
            const elapsed = Math.max(0, nowMs() - startTime);
            const frame = runStep(elapsed, true);
            if (!settled && frame && !frame.done) {
              scheduleNext();
            }
          }, 16);
          if (timerId && typeof timerId.unref === "function") {
            timerId.unref();
          }
        }
      };
      scheduleNext();
    }

    return handle;
  }

  /**
   * Smoothly transition the figure to a target `FigureSpec` or RFC 6902 JSON Patch.
   *
   * Returns a cancellable `TransitionHandle` with `{ cancel(), step(elapsedMs), isActive(), finished }`.
   */
  transitionTo(
    targetSpecOrPatch,
    { durationMs = 450, easing = "cubicInOut", onFrame, onComplete, manual = false } = {}
  ) {
    this._assertAlive();
    if (this._activeTransition) {
      this._activeTransition.cancel();
    }

    if (isJsonPatchInput(targetSpecOrPatch)) {
      const patchJson = normalizePatchJson(targetSpecOrPatch);
      this.figure.begin_transition_patch(patchJson, durationMs, easing);
    } else {
      const specJson = normalizeSpecJson(targetSpecOrPatch);
      this.figure.begin_transition_spec(specJson, durationMs, easing);
    }

    return this._startTransitionLoop({ durationMs, onFrame, onComplete, manual });
  }

  /**
   * Deterministically step the active transition to `elapsedMs` (useful in Node/headless tests).
   */
  stepTransition(elapsedMs) {
    this._assertAlive();
    if (this._activeTransition) {
      return this._activeTransition.step(elapsedMs);
    }
    const frame = parseJsonResult(this.figure.step_transition(elapsedMs));
    if (frame && typeof frame.svg === "string") {
      this._lastSvg = frame.svg;
      this._writeMarkup(
        this._renderMode === "embed" ? this.figure.render_embed_html() : frame.svg
      );
    }
    return frame;
  }

  /** Cancel any active transition. */
  cancelTransition() {
    if (this._activeTransition) {
      this._activeTransition.cancel();
    } else if (!this._disposed && typeof this.figure.cancel_transition === "function") {
      this.figure.cancel_transition();
    }
  }

  /** Return `true` while a keyframe transition is running. */
  isTransitioning() {
    this._assertAlive();
    if (this._activeTransition && this._activeTransition.isActive()) {
      return true;
    }
    if (typeof this.figure.is_transitioning === "function") {
      return !!this.figure.is_transitioning();
    }
    return false;
  }

  /**
   * Subscribe to a D3-style mark interaction event (`"click"`, `"hover"`, `"hoverOut"`,
   * `"dragStart"`, `"drag"`, `"dragEnd"`, `"brush"`). Returns an unsubscribe function.
   */
  on(eventName, handler) {
    this._assertAlive();
    if (!SUPPORTED_EVENTS.has(eventName)) {
      throw new TypeError(
        `Unsupported Plotato event "${eventName}"; expected one of ${Array.from(SUPPORTED_EVENTS).join(", ")}`
      );
    }
    if (typeof handler !== "function") {
      throw new TypeError("Event handler must be a function");
    }
    let set = this._listeners.get(eventName);
    if (!set) {
      set = new Set();
      this._listeners.set(eventName, set);
    }
    set.add(handler);
    return () => this.off(eventName, handler);
  }

  /** Unsubscribe a handler from a mark interaction event (or all handlers for `eventName`). */
  off(eventName, handler) {
    const set = this._listeners.get(eventName);
    if (!set) return;
    if (typeof handler === "function") {
      set.delete(handler);
    } else {
      set.clear();
    }
  }

  /** Map SVG screen coordinates `(px, py)` on `axesId` into data space `[x, y] | null`. */
  screenToData(axesId, px, py) {
    this._assertAlive();
    if (typeof this.figure.screen_to_data === "function") {
      return parseJsonResult(this.figure.screen_to_data(axesId, px, py));
    }
    const hit = this.hitTest(px, py);
    return hit ? [hit.data_x, hit.data_y] : null;
  }

  /** Map data coordinates `(x, y)` on `axesId` into SVG screen coordinates `[px, py] | null`. */
  dataToScreen(axesId, x, y) {
    this._assertAlive();
    if (typeof this.figure.data_to_screen === "function") {
      return parseJsonResult(this.figure.data_to_screen(axesId, x, y));
    }
    return null;
  }

  /** Nearest-mark geometric hit-test at SVG coordinates `(px, py)` within `radiusPx`. */
  hitTestMark(px, py, radiusPx) {
    this._assertAlive();
    if (typeof this.figure.hit_test_mark === "function") {
      return parseJsonResult(
        this.figure.hit_test_mark(px, py, typeof radiusPx === "number" ? radiusPx : null)
      );
    }
    const hit = this.hitTest(px, py, radiusPx);
    if (!hit || !hit.snapped) return null;
    return {
      axes_id: hit.axes_id,
      series_index: hit.series_idx ?? 0,
      series_label: hit.label ?? undefined,
      series_kind: "scatter",
      point_index: hit.point_idx ?? 0,
      data_x: hit.data_x,
      data_y: hit.data_y,
      screen_x: hit.svg_x,
      screen_y: hit.svg_y,
      distance_px: hit.distance_pt ?? 0,
      value: hit.data_y,
    };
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

  _selectBoxInternal(x0, y0, x1, y1, rawEvent = null) {
    const sel = parseJsonResult(this.figure.select_box(x0, y0, x1, y1));
    this._emitBrushEvent(sel, rawEvent);
    return sel;
  }

  /** Perform rectangular brush selection in SVG point coordinates and notify `onBrush` / `"brush"`. */
  selectBox(x0, y0, x1, y1) {
    this._assertAlive();
    return this._selectBoxInternal(x0, y0, x1, y1, null);
  }

  /** Perform rectangular brush selection in data coordinates on `axesId` and notify `onBrush` / `"brush"`. */
  selectBoxData(axesId, xmin, xmax, ymin, ymax) {
    this._assertAlive();
    const sel = parseJsonResult(this.figure.select_box_data(axesId, xmin, xmax, ymin, ymax));
    this._emitBrushEvent(sel, null);
    return sel;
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
    this.cancelTransition();
    this._disposed = true;
    this._hoveredMark = null;
    this._listeners.clear();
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
      if (typeof this.figure.onControl === "function") {
        this.figure.onControl(null);
      }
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
